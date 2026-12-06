"""Full NCCL MoE ablation of metadata fusion only; expert/transport kernels identical.

This is not an all-PyTorch MoE comparison. The pure-PyTorch isolated pairs are
measured by benchmark_torch_fusion.py. Here both paths share pack, stable sort,
plan, expert GEMMs, owner reduction, combine and two fixed-capacity A2As.
"""
import argparse
from datetime import timedelta,datetime,timezone
import gc,hashlib,json,os
from pathlib import Path
import sys,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--tokens',type=int,nargs='+',default=[16,128,256]);p.add_argument('--repeats',type=int,default=40);p.add_argument('--warmup',type=int,default=5);p.add_argument('--layers',type=int,default=2);p.add_argument('--reverse',action='store_true')
 a=p.parse_args()
 import torch,torch.distributed as dist,triton
 from experiments.workspace_reuse.core import ep_forward
 from experiments.prefill_piecewise.benchmark_r4 import summarize
 dev=torch.device('cuda',int(os.environ['LOCAL_RANK']));torch.cuda.set_device(dev);torch.set_grad_enabled(False)
 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 dist.init_process_group('nccl',timeout=timedelta(seconds=180),device_id=dev)
 rank,P=dist.get_rank(),dist.get_world_size();E,H,FH,K=128,2048,768,8
 if E%P:raise ValueError('E divisible by P')
 L=E//P
 if rank==0:a.output.mkdir(parents=True,exist_ok=False)
 dist.barrier()
 torch.manual_seed(731+rank)
 up=torch.randn(L,2*FH,H,device=dev,dtype=torch.bfloat16)*H**-.5
 down=torch.randn(L,H,FH,device=dev,dtype=torch.bfloat16)*FH**-.5
 report=dict(rank=rank,status='running',scope='full MoE metadata-only ablation; both paths already use Triton expert/layout kernels, not full PyTorch',quantization=False,pipeline=False,ep_size=P,hidden_size=H,expert_hidden_size=FH,num_experts=E,top_k=K,dtype='BF16',chunk_size=None,arguments=vars(a)|{'output':str(a.output)},environment=dict(torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,nccl=torch.cuda.nccl.version(),gpu=torch.cuda.get_device_name(),visible_devices=os.getenv('CUDA_VISIBLE_DEVICES')),rows=[],sources={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),ROOT/'experiments/workspace_reuse/core.py',ROOT/'experiments/workspace_reuse/metadata.py']})
 path=a.output/f'rank{rank}.json'
 def save():path.write_text(json.dumps(report,indent=2))
 save()
 for N in (a.tokens[::-1] if a.reverse else a.tokens):
  for routing in (['hot','uniform'] if a.reverse else ['uniform','hot']):
   def inputs(seed):
    torch.manual_seed(seed+rank*1009+N)
    x=torch.randn(N,H,device=dev,dtype=torch.bfloat16)*.5
    ids=torch.randn(N,E if routing=='uniform' else L,device=dev).topk(K,-1).indices.int()
    w=torch.softmax(torch.randn(N,K,device=dev),-1)
    return x,ids,w
   x,ids,w=inputs(901)
   def once(fused):return ep_forward(x,ids,w,up,down,dist.group.WORLD,N,fused_metadata=fused)
   def repeat(fused):
    for _ in range(a.layers):out=once(fused)
    return out
   torch.testing.assert_close(once(False),once(True),atol=0,rtol=0)
   graphs={};outputs={}
   for name,fused in [('unfused_metadata',False),('fused_metadata',True)]:
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     for _ in range(a.warmup):repeat(fused)
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):outputs[name]=repeat(fused)
    graphs[name]=graph
   for seed in [902,903,904]:
    nx,ni,nw=inputs(seed);x.copy_(nx);ids.copy_(ni);w.copy_(nw)
    expected=once(False)
    for name,g in graphs.items():
     g.replay();torch.testing.assert_close(outputs[name],expected,atol=0,rtol=0)
   for g in graphs.values():
    for _ in range(a.warmup):g.replay()
   torch.cuda.synchronize()
   samples={n:[] for n in graphs}
   for i in range(a.repeats):
    order=list(graphs)
    if (i+int(a.reverse))%2:order.reverse()
    for name in order:
     dist.barrier();torch.cuda.synchronize()
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     start.record();graphs[name].replay();end.record();end.synchronize()
     samples[name].append(start.elapsed_time(end)/a.layers)
   measured={}
   for name,values in samples.items():
    v=torch.tensor(values,device=dev,dtype=torch.float64);dist.all_reduce(v,op=dist.ReduceOp.MAX)
    measured[name]=summarize(v.tolist())
   row=dict(tokens=N,batch_size=N,seq_len=1,routing=routing,capacity=N,exact=True,changed_input_graph_replays=3,measurements_ms=measured)
   row['reduction_pct']=(1-measured['fused_metadata']['median']/measured['unfused_metadata']['median'])*100
   report['rows'].append(row);save()
   if rank==0:print(json.dumps(dict(tokens=N,routing=routing,unfused_ms=measured['unfused_metadata']['median'],fused_ms=measured['fused_metadata']['median'],reduction_pct=row['reduction_pct'])),flush=True)
   for g in graphs.values():g.reset()
   del graphs,outputs;gc.collect()
 report['status']='completed';save();dist.barrier();torch.cuda.synchronize()
 # Same bounded benchmark shutdown convention as other captured NCCL checks.
 sys.stdout.flush();sys.stderr.flush();os._exit(0)


if __name__=='__main__':
 try:main()
 except Exception:
  traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
