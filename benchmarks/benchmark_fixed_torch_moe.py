"""Same-protocol full EP comparison: pure PyTorch fixed MoE vs current kernels.

Inputs are already routed [N,H]/[N,K], keeping Router identical and outside
both measurements. Counts/metadata are regenerated on every call. CPU reference
syncs and Python expert scheduling are included in eager forward latencies.
"""
import argparse
from datetime import timedelta,datetime,timezone
import gc,hashlib,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--tokens',type=int,nargs='+',default=[16,64,128,256]);p.add_argument('--routing',nargs='+',choices=['uniform','hot'],default=['uniform','hot']);p.add_argument('--top-k',type=int,default=8);p.add_argument('--hidden-size',type=int,default=2048);p.add_argument('--expert-hidden-size',type=int,default=768);p.add_argument('--num-experts',type=int,default=128)
 p.add_argument('--repeats',type=int,default=40);p.add_argument('--warmup',type=int,default=5);p.add_argument('--reverse',action='store_true');p.add_argument('--profile',action='store_true');p.add_argument('--profile-repeat',type=int,default=3)
 a=p.parse_args()
 import torch,torch.distributed as dist,triton
 from reference.fixed_moe_torch import fixed_moe_torch
 from reference.moe import ep_forward_reference
 from experiments.workspace_reuse.core import ep_forward
 from experiments.prefill_piecewise.benchmark_r4 import summarize
 dev=torch.device('cuda',int(os.environ['LOCAL_RANK']));torch.cuda.set_device(dev);torch.set_grad_enabled(False)
 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 dist.init_process_group('nccl',timeout=timedelta(seconds=180),device_id=dev)
 rank,P=dist.get_rank(),dist.get_world_size();E,H,FH,K=a.num_experts,a.hidden_size,a.expert_hidden_size,a.top_k
 if E%P or K>E//P:raise ValueError('E%P==0 and K<=E/P for hotspot required')
 L=E//P
 if rank==0:a.output.mkdir(parents=True,exist_ok=False)
 dist.barrier()
 gen=torch.Generator(device=dev).manual_seed(731+rank)
 up=torch.randn(L,2*FH,H,device=dev,dtype=torch.bfloat16,generator=gen)*H**-.5
 down=torch.randn(L,H,FH,device=dev,dtype=torch.bfloat16,generator=gen)*FH**-.5
 report=dict(rank=rank,status='running',scope='full fixed/deduplicated MoE; same two A2As/payload/dtype/rounding, Router precomputed and excluded',quantization=False,pipeline=False,arguments=vars(a)|{'output':str(a.output)},environment=dict(torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,nccl=torch.cuda.nccl.version(),gpu=torch.cuda.get_device_name(),visible_devices=os.getenv('CUDA_VISIBLE_DEVICES')),rows=[],sources={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),ROOT/'reference/fixed_moe_torch.py',ROOT/'experiments/workspace_reuse/core.py',ROOT/'experiments/workspace_reuse/metadata.py',ROOT/'jkep/distributed/dedup.py',ROOT/'reference/moe.py',ROOT/'reference/expert.py']})
 path=a.output/f'rank{rank}.json'
 def save():path.write_text(json.dumps(report,indent=2))
 def compare(x,y):
  assert x.shape==y.shape and x.dtype==y.dtype and x.device==y.device
  assert torch.isfinite(x).all() and torch.isfinite(y).all()
  torch.testing.assert_close(x,y,atol=.02,rtol=.02)
  d=x.float()-y.float()
  return dict(max_abs=float(d.abs().max()) if d.numel() else 0.,relative_l2=float(d.norm()/x.float().norm().clamp_min(1e-20)),exact=bool(torch.equal(x,y)),atol=.02,rtol=.02)
 save();profile_started=False
 for N in (a.tokens[::-1] if a.reverse else a.tokens):
  for routing in (a.routing[::-1] if a.reverse else a.routing):
   def inputs(seed):
    gen=torch.Generator(device=dev).manual_seed(seed+rank*1009+N)
    x=torch.randn(N,H,device=dev,dtype=torch.bfloat16,generator=gen)*.5
    ids=torch.randn(N,E if routing=='uniform' else L,device=dev,generator=gen).topk(K,-1).indices.int()
    w=torch.softmax(torch.randn(N,K,device=dev,generator=gen),-1)
    return x,ids,w
   x,ids,w=inputs(901)
   def torch_run():return fixed_moe_torch(x,ids,w,up,down,dist.group.WORLD,N)
   def fused_run():return ep_forward(x,ids,w,up,down,dist.group.WORLD,N,fused_metadata=True)
   baseline=torch_run();current=fused_run()
   validation=dict(torch_vs_current=compare(baseline,current))
   # Independent course13-style variable/branch Reference avoids shared packing.
   independent,_=ep_forward_reference(x,ids,w,up,down,dist.group.WORLD)
   validation['torch_vs_independent']=compare(independent,baseline)
   validation['current_vs_independent']=compare(independent,current)
   stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(stream):
    for _ in range(a.warmup):fused_run()
   torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph,stream=stream):graph_output=fused_run()
   functions={'torch_eager':torch_run,'current_eager':fused_run,'current_graph':graph.replay}
   changed=[]
   for seed in [902,903]:
    nx,ni,nw=inputs(seed);x.copy_(nx);ids.copy_(ni);w.copy_(nw)
    b=torch_run();f=fused_run();v=compare(b,f);graph.replay();torch.testing.assert_close(graph_output,f,atol=0,rtol=0);changed.append(v)
   for fn in functions.values():
    for _ in range(a.warmup):fn()
   torch.cuda.synchronize()
   if a.profile:
    if not profile_started:torch.cuda.profiler.start();profile_started=True
    for name,fn in functions.items():
     dist.barrier();torch.cuda.synchronize()
     with torch.cuda.nvtx.range(f'FULLFUSION_{name}_N{N}_{routing}_rank{rank}'):
      for _ in range(a.profile_repeat):fn()
      torch.cuda.synchronize()
    sample={}
   else:
    sample={n:dict(cuda_ms=[],wall_ms=[]) for n in functions}
    for i in range(a.repeats):
     names=list(functions);shift=i%len(names);names=names[shift:]+names[:shift]
     if (i+int(a.reverse))%2:names.reverse()
     for name in names:
      dist.barrier();torch.cuda.synchronize()
      start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
      t=time.perf_counter();start.record();functions[name]();end.record();end.synchronize()
      sample[name]['cuda_ms'].append(start.elapsed_time(end));sample[name]['wall_ms'].append((time.perf_counter()-t)*1000)
    for name in functions:
     for metric in ['cuda_ms','wall_ms']:
      v=torch.tensor(sample[name][metric],device=dev,dtype=torch.float64);dist.all_reduce(v,op=dist.ReduceOp.MAX)
      sample[name][metric]=summarize(v.cpu().tolist())
   row=dict(tokens=N,batch_size=N,seq_len=1,routing=routing,top_k=K,hidden_size=H,expert_hidden_size=FH,num_experts=E,ep_size=P,dtype='BF16',chunk_size=None,capacity=N,validation=validation,changed_input_validation=changed,graph_vs_current_exact=True,measurements=sample,
     communication_calls=2,forward_message_bytes=P*N*(2*H+8*K),return_message_bytes=P*N*2*H)
   report['rows'].append(row);save()
   if rank==0:print(json.dumps(dict(tokens=N,routing=routing,ms={n:v['cuda_ms']['median'] for n,v in sample.items()},validation=validation)),flush=True)
   graph.reset();gc.collect()
 if profile_started:torch.cuda.profiler.stop()
 report['status']='completed';save();dist.barrier();torch.cuda.synchronize();sys.stdout.flush();sys.stderr.flush();os._exit(0)


if __name__=='__main__':
 try:main()
 except Exception:
  traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
