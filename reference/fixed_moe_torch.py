"""Pure PyTorch fixed-capacity, token/owner-deduplicated MoE comparison baseline.

Matches the current BF16 backend's message layouts, two NCCL A2As, SwiGLU
rounding boundaries, routing weights and slot/owner reduction order. Does not
import or execute Triton/CUDA custom kernels. Derived from existing pure-torch
reference/expert.py and jkep/distributed/dedup.py rather than changing the
GELU expert of earlier courses. Expert offsets are read to CPU each forward:
this readable baseline is eager-only and does not cache routes/active experts.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from jkep.distributed.dedup import pack_token_owners_fixed,reduce_owner_branches,combine_owner_partials
from jkep.distributed.topology import ExpertParallelTopology


def split_message(buffer: torch.Tensor, hidden: int, top_k: int):
    """uint8 [P*C,2H+8K] -> strided BF16 X/int32 IDs/FP32 weights, no copy."""
    return (buffer[:,:2*hidden].view(torch.bfloat16),
            buffer[:,2*hidden:2*hidden+4*top_k].view(torch.int32),
            buffer[:,2*hidden+4*top_k:].view(torch.float32))


def fixed_moe_torch(tokens: torch.Tensor, expert_ids: torch.Tensor,
                    routing_weights: torch.Tensor, gate_up: torch.Tensor,
                    down: torch.Tensor, group: dist.ProcessGroup,
                    capacity: int) -> torch.Tensor:
    """BF16 CUDA [N,H] -> original-order BF16 CUDA [N,H].

    IDs [N,K] int32/int64 and weights [N,K] FP32 are unexpanded, same device.
    X and expert weights contiguous; w13 [L,2F,H], w2 [L,H,F], gate before up.
    P=group size, rank r owns experts [r*L,(r+1)*L). C>=all ranks' N is provided
    consistently by the caller. X/ID/weight messages are destination-major on
    send, source-major after A2A. Both split units are fixed bytes/peer (forward)
    and BF16 rows/peer (return), no count exchange. All ranks enter forward A2A
    then return A2A including empty sources. Default stream executes in order.
    No async/pipeline, no quantization, no graph or route/plan cache.
    """
    if not tokens.is_cuda or tokens.dtype!=torch.bfloat16 or dist.get_backend(group)!='nccl':
        raise ValueError('requires CUDA BF16 tokens and NCCL group')
    n,h=tokens.shape;k=expert_ids.shape[1]
    p,r=dist.get_world_size(group),dist.get_rank(group);local=gate_up.shape[0]
    if capacity<max(1,n) or gate_up.shape!=(local,2*down.shape[-1],h) or down.shape!=(local,h,down.shape[-1]):
        raise ValueError('capacity/weight layout does not match N,H,F,L')
    topology=ExpertParallelTopology(local*p,p,r)
    packed=pack_token_owners_fixed(tokens,expert_ids,routing_weights,topology,capacity)
    send=torch.empty((p*capacity,2*h+8*k),device=tokens.device,dtype=torch.uint8)
    sx,si,sw=split_message(send,h,k)
    sx.copy_(packed.packed_tokens);si.copy_(packed.packed_expert_ids);sw.copy_(packed.packed_routing_weights)
    received=torch.empty_like(send)
    dist.all_to_all_single(received,send,group=group)
    rx,ids,weights=split_message(received,h,k)
    u=rx.shape[0];rows=u*k
    flat=ids.reshape(-1).long()
    local_ids=torch.where(flat>=0,flat%local,-1)
    order=torch.argsort(local_ids,stable=True)
    # One fresh histogram and host read; no cached counts, active-expert list or slices.
    counts=torch.bincount(local_ids+1,minlength=local+1).tolist()
    begin=counts[0]
    expert_tokens=torch.empty((rows,h),device=tokens.device,dtype=tokens.dtype)
    expert_tokens[begin:].copy_(rx.index_select(0,order[begin:]//k))
    expert_weights=weights.reshape(-1).index_select(0,order)
    branches=torch.empty((rows,h),device=tokens.device,dtype=tokens.dtype)
    start=begin
    for e,count in enumerate(counts[1:]):
        if count:
            gu=F.linear(expert_tokens[start:start+count],gate_up[e])
            g,up=gu.chunk(2,-1)
            activated=F.silu(g)*up
            accum=torch.mm(activated,down[e].t(),out_dtype=torch.float32)
            branches[start:start+count]=(accum*expert_weights[start:start+count,None]).to(tokens.dtype)
        start+=count
    position=torch.empty_like(order);position[order]=torch.arange(rows,device=tokens.device)
    lookup=torch.where(ids>=0,position.view(u,k),-1)
    partials=reduce_owner_branches(branches,lookup,model_dtype=tokens.dtype)
    returned=torch.empty_like(partials)
    dist.all_to_all_single(returned,partials,group=group)
    return combine_owner_partials(returned,packed.restore_index)
