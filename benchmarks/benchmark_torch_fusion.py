"""Pure-PyTorch operation groups versus the BF16 backend's actual Triton kernels.

One GPU; P models EP receive layout, no NCCL/remote transfer in these timings.
All reference callables use torch only; no torch.compile, Triton or custom ops.
Graph replay removes Python submission effects on BOTH sides. Sorting and input
construction are excluded from isolated pairs and called out in the report.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.prefill_piecewise.benchmark_r4 import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokens',type=int,nargs='+',default=[16,64,128,256])
    p.add_argument('--routing',choices=['uniform','hot'],nargs='+',default=['uniform','hot'])
    p.add_argument('--groups',nargs='+',default=['pack','ids','plan','gather','gate_up','down','owner_reduce','combine','metadata_pair'])
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--repeats',type=int,default=60)
    p.add_argument('--unroll',type=int,default=4)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--reverse',action='store_true')
    a=p.parse_args()
    if a.output.exists():p.error('new output required')
    if any(n<1 or n>256 for n in a.tokens):p.error('1<=N<=256')
    if min(a.warmup,a.repeats,a.unroll)<1:p.error('positive counts')
    import torch
    import torch.nn.functional as F
    import triton
    from jkep.distributed.dedup import pack_token_owners_fixed,reduce_owner_branches,combine_owner_partials
    from jkep.distributed.topology import ExpertParallelTopology
    from jkep.kernels.dedup_triton import (_fixed_owner_pack_kernel,_reduce_owner_kernel,
        _combine_owner_kernel,split_owner_rows,_block_h)
    from jkep.kernels.grouped_gemm.triton_impl import (_plan_kernel,_tile_config,
        grouped_gate_up_swiglu_kernel,grouped_gemm_kernel,build_device_plan)
    from experiments.workspace_reuse.metadata import local_ids_kernel,gather_metadata_kernel
    torch.set_grad_enabled(False)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    dev=torch.device('cuda',0)
    P,H,FH,E,K=4,2048,768,128,8
    L=E//P;topology=ExpertParallelTopology(E,P,0)
    torch.manual_seed(731)
    up=torch.randn(L,2*FH,H,device=dev,dtype=torch.bfloat16)*H**-.5
    down=torch.randn(L,H,FH,device=dev,dtype=torch.bfloat16)*FH**-.5
    report=dict(started=datetime.now(timezone.utc).isoformat(),scope='isolated same-layout GPU operation groups; single GPU, no full MoE/NCCL',
        pure_torch_reference=True,torch_compile=False,quantization=False,pipeline=False,rows=[],arguments=vars(a)|{'output':str(a.output)},
        environment=dict(torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),gpu=torch.cuda.get_device_name(),visible_devices=os.getenv('CUDA_VISIBLE_DEVICES')),
        source_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),ROOT/'jkep/distributed/dedup.py',ROOT/'experiments/workspace_reuse/metadata.py',ROOT/'jkep/kernels/dedup_triton.py',ROOT/'jkep/kernels/grouped_gemm/triton_impl.py']})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    profile_started=False
    for N in (list(reversed(a.tokens)) if a.reverse else a.tokens):
      for routing in (list(reversed(a.routing)) if a.reverse else a.routing):
        torch.manual_seed(781+N)
        U,R=P*N,P*N*K
        x=torch.randn(N,H,device=dev,dtype=torch.bfloat16)
        src_ids=torch.randn(N,E,device=dev).topk(K,-1).indices.int()
        src_w=torch.softmax(torch.randn(N,K,device=dev),-1)
        if routing=='hot':src_ids=torch.randn(N,L,device=dev).topk(K,-1).indices.int()
        raw=torch.empty(U,2*H+8*K,device=dev,dtype=torch.uint8)
        recv,ids,weights=split_owner_rows(raw,H,K,torch.bfloat16)
        recv.copy_(torch.randn(U,H,device=dev,dtype=torch.bfloat16))
        selected=torch.randn(U,E if routing=='uniform' else L,device=dev).topk(K,-1).indices.int()
        ids.copy_(torch.where(selected<L,selected,-1))
        weights.copy_(torch.where(selected<L,torch.softmax(torch.randn(U,K,device=dev),-1),0))
        local=torch.where(ids.reshape(-1).long()>=0,ids.reshape(-1).long()%L,-1)
        origin=torch.argsort(local,stable=True)
        sorted_local=local[origin]
        begin=int((local<0).sum())
        bm,bnf,bk,warps,stages=_tile_config(torch.bfloat16,R,fused_swiglu=True)
        bmd,bnd,bkd,wd,sd=_tile_config(torch.bfloat16,R)
        assert bm==bmd
        plan=build_device_plan(local,origin,L,bm)
        offsets=plan.offsets;Q=plan.tile_experts.numel();bh=_block_h(H)
        bounds=offsets.cpu().tolist()  # Inputs/known slices for isolated expert microbenchmarks only.
        valid_slices=[(e,bounds[e],bounds[e+1]) for e in range(L) if bounds[e+1]>bounds[e]]
        packed=torch.empty(R,H,device=dev,dtype=torch.bfloat16)
        packed[begin:]=recv.index_select(0,origin[begin:]//K)
        pw=weights.reshape(-1).index_select(0,origin)
        pos=torch.empty_like(origin);pos[origin]=torch.arange(R,device=dev)
        activated=torch.randn(R,FH,device=dev,dtype=torch.bfloat16)*.2
        branches=torch.randn(R,H,device=dev,dtype=torch.bfloat16)*.2
        lookup=torch.where(ids>=0,pos.view(U,K),-1)
        returned=torch.randn(U,H,device=dev,dtype=torch.bfloat16)*.2
        source_pack=pack_token_owners_fixed(x,src_ids,src_w,topology,N)
        restore=source_pack.restore_index
        # Actual kernel outputs; inputs retain the byte-packed production strides.
        pack_raw=torch.empty_like(raw);px,pi,pwout=split_owner_rows(pack_raw,H,K,torch.bfloat16)
        restore_out=torch.empty_like(restore);cnt=torch.empty(P,device=dev,dtype=torch.int32)
        li=torch.empty(R,device=dev,dtype=torch.int64);ci=torch.empty(R,device=dev,dtype=torch.int32)
        ox=torch.empty_like(packed);ow=torch.empty_like(pw);op=torch.empty_like(pos)
        oo=torch.empty(L+1,device=dev,dtype=torch.int64);oe=torch.empty(Q,device=dev,dtype=torch.int64);orr=torch.empty_like(oe)
        ga=torch.empty(R,FH,device=dev,dtype=torch.bfloat16);dy=torch.empty_like(branches)
        red=torch.empty(U,H,device=dev,dtype=torch.bfloat16);combined=torch.empty(N,H,device=dev,dtype=torch.bfloat16)
        def pack_torch():
            b=pack_token_owners_fixed(x,src_ids,src_w,topology,N)
            raw_out=torch.empty_like(raw);tx,ti,tw=split_owner_rows(raw_out,H,K,torch.bfloat16)
            tx.copy_(b.packed_tokens);ti.copy_(b.packed_expert_ids);tw.copy_(b.packed_routing_weights)
            return tx,ti,tw,b.restore_index,b.send_splits.int()
        def pack_triton():
            bn=triton.next_power_of_2(N);bhp=max(min(triton.next_power_of_2(H),8192//bn),16)
            _fixed_owner_pack_kernel[(P,triton.cdiv(H,bhp))](x,src_ids,src_w,px,pi,pwout,restore_out,cnt,N,N,px.stride(0),pi.stride(0),H,K,L,bn,triton.next_power_of_2(K),bhp,64,num_warps=4)
            return px,pi,pwout,restore_out,cnt
        def ids_torch():
            flat=ids.reshape(-1).long()
            return torch.where(flat>=0,flat%L,-1),ids.contiguous()
        def ids_triton():
            local_ids_kernel[(triton.cdiv(R,256),)](ids,li,ci,R,K,ids.stride(0),L,256)
            return li,ci.view(U,K)
        def plan_torch():
            sorted_ids=local.index_select(0,origin)
            boundaries=torch.searchsorted(sorted_ids,torch.arange(L+1,device=dev,dtype=torch.int64))
            tiles=(boundaries[1:]-boundaries[:-1]+bm-1)//bm
            ends=tiles.cumsum(0);tile=torch.arange(Q,device=dev)
            expert=torch.searchsorted(ends,tile,right=True)
            previous=torch.cat((torch.zeros(1,device=dev,dtype=torch.int64),ends))
            row=(tile-previous.index_select(0,expert.clamp(max=L)))*bm
            return boundaries,torch.where(expert<L,expert,-1),row
        def plan_triton():
            _plan_kernel[(1,)](local,origin,oo,oe,orr,R,L,1,bm,Q,(R+1).bit_length(),triton.next_power_of_2(L+1),triton.next_power_of_2(Q),num_warps=4)
            return oo,oe,orr
        def gather_torch():
            out=torch.empty_like(packed)
            out[begin:].copy_(recv.index_select(0,origin[begin:]//K))
            w=weights.reshape(-1).index_select(0,origin).contiguous()
            position=torch.empty_like(origin);position[origin]=torch.arange(R,device=dev)
            return out,w,position
        def gather_triton():
            gather_metadata_kernel[(R,triton.cdiv(H,bh))](recv,weights,origin,offsets,ox,ow,op,recv.stride(0),weights.stride(0),H,K,bh,num_warps=4)
            return ox,ow,op
        def gate_torch():
            out=torch.empty_like(activated)
            for e,b,end in valid_slices:
                gu=F.linear(packed[b:end],up[e]);g,u=gu.chunk(2,-1)
                out[b:end]=F.silu(g)*u
            return out
        def gate_triton():
            grouped_gate_up_swiglu_kernel[(Q,triton.cdiv(FH,bnf))](packed,up,ga,offsets,plan.tile_experts,plan.tile_rows,H,FH,bm,bnf,bk,num_warps=warps,num_stages=stages)
            return ga
        def down_torch():
            out=torch.empty_like(branches)
            for e,b,end in valid_slices:
                accum=torch.mm(activated[b:end],down[e].t(),out_dtype=torch.float32)
                out[b:end]=(accum*pw[b:end,None]).to(torch.bfloat16)
            return out
        def down_triton():
            grouped_gemm_kernel[(Q,triton.cdiv(H,bnd))](activated,down,dy,offsets,plan.tile_experts,plan.tile_rows,pw,True,FH,H,bmd,bnd,bkd,num_warps=wd,num_stages=sd,enable_fp_fusion=False)
            return dy
        def reduce_torch():return reduce_owner_branches(branches,lookup,model_dtype=torch.bfloat16)
        def reduce_triton():
            _reduce_owner_kernel[(U,triton.cdiv(H,bh))](branches,pos,ids.contiguous(),red,H,K,bh,num_warps=4,enable_fp_fusion=False)
            return red
        def combine_torch():return combine_owner_partials(returned,restore)
        def combine_triton():
            _combine_owner_kernel[(N,triton.cdiv(H,bh))](returned,restore,combined,N,H,P,bh,num_warps=4,enable_fp_fusion=False)
            return combined
        def metadata_torch():return ids_torch(),gather_torch()
        def metadata_triton():return ids_triton(),gather_triton()
        pairs=dict(pack=(pack_torch,pack_triton),ids=(ids_torch,ids_triton),plan=(plan_torch,plan_triton),gather=(gather_torch,gather_triton),gate_up=(gate_torch,gate_triton),down=(down_torch,down_triton),owner_reduce=(reduce_torch,reduce_triton),combine=(combine_torch,combine_triton),metadata_pair=(metadata_torch,metadata_triton))
        # Remove a production-irrelevant .contiguous() from reduction by using the
        # same already-contiguous ID input on both sides of that isolated pair.
        reduce_ids=ids.contiguous()
        def reduce_triton():
            _reduce_owner_kernel[(U,triton.cdiv(H,bh))](branches,pos,reduce_ids,red,H,K,bh,num_warps=4,enable_fp_fusion=False)
            return red
        pairs['owner_reduce']=(reduce_torch,reduce_triton)
        valid_tokens=source_pack.packed_expert_ids.ge(0).any(-1)
        max_errors={}
        def check(group,t,f):
            def exact(v,w):
                assert v.shape==w.shape and v.dtype==w.dtype and v.device==w.device
                torch.testing.assert_close(v,w,atol=0,rtol=0)
            if group=='pack':
                exact(t[0][valid_tokens],f[0][valid_tokens])
                for v,w in zip(t[1:],f[1:],strict=True):exact(v,w)
            elif group=='gather':
                exact(t[0][begin:],f[0][begin:]);exact(t[1],f[1]);exact(t[2],f[2])
            elif group=='metadata_pair':check('ids',t[0],f[0]);check('gather',t[1],f[1])
            elif group=='plan':
                exact(t[0],f[0]);exact(t[1],f[1]);valid=t[1]>=0;exact(t[2][valid],f[2][valid])
            elif group in ['gate_up','down']:
                v,w=t[begin:],f[begin:]
                assert v.shape==w.shape and v.dtype==w.dtype and v.device==w.device
                assert torch.isfinite(v).all() and torch.isfinite(w).all()
                torch.testing.assert_close(v,w,atol=.02,rtol=.02)
                diff=(v.float()-w.float())
                max_errors[group]=dict(max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/v.float().norm().clamp_min(1e-20)),exact=bool(torch.equal(v,w)),atol=.02,rtol=.02)
            elif isinstance(t,tuple):
                for v,w in zip(t,f,strict=True):exact(v,w)
            else:exact(t,f)
        for group in a.groups:
            if group not in pairs:raise ValueError(group)
            functions=pairs[group]
            check(group,functions[0](),functions[1]())
            graphs=[];outputs=[];streams=[]
            for fn in functions:
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(a.warmup):fn()
                torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(a.unroll):result=fn()
                graphs.append(graph);outputs.append(result);streams.append(stream)
                for _ in range(a.warmup):graph.replay()
                torch.cuda.synchronize()
            check(group,*outputs)
            samples=[[],[]]
            if a.profile:
                # One operation group per replay (--unroll 1 for profiling).
                if not profile_started:
                    torch.cuda.profiler.start();profile_started=True
                for label,graph in zip(['torch','triton'],graphs,strict=True):
                    with torch.cuda.nvtx.range(f'FUSION_{group}_{label}_N{N}_{routing}'):
                        for _ in range(3):graph.replay()
                        torch.cuda.synchronize()
            else:
                for iteration in range(a.repeats):
                    order=[0,1] if (iteration+int(a.reverse))%2==0 else [1,0]
                    for j in order:
                        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        start.record();graphs[j].replay();end.record();end.synchronize()
                        samples[j].append(start.elapsed_time(end)*1000/a.unroll)
            check(group,*outputs)
            row=dict(group=group,tokens=N,routing=routing,ep_size=P,hidden_size=H,expert_hidden_size=FH,num_experts=E,top_k=K,batch_size=None,seq_len=None,dtype='BF16',chunk_size=None,capacity=N,unique_receive_rows=U,branch_capacity=R,valid_branches=R-begin,nonempty_experts=len(valid_slices),verified=True,comparison='exact' if group not in ['gate_up','down'] else max_errors[group],profile_only=a.profile)
            if not a.profile:
                row.update(torch_us=summarize(samples[0]),triton_us=summarize(samples[1]))
                row['speedup']=row['torch_us']['median']/row['triton_us']['median']
                row['latency_reduction_pct']=(1-1/row['speedup'])*100
            report['rows'].append(row);save()
            print(json.dumps({k:v for k,v in row.items() if k in ['group','tokens','routing','speedup','latency_reduction_pct','comparison']},allow_nan=False),flush=True)
            for graph in graphs:graph.reset()
            del graphs,outputs,streams
            gc.collect()
        torch.cuda.synchronize()
    if profile_started:torch.cuda.profiler.stop()
    report['status']='completed';save()


if __name__=='__main__':main()
