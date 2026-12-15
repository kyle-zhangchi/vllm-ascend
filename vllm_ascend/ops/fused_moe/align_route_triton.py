"""Use a single vector launch for contiguous-EP BF16 route metadata."""

import torch
import triton
import triton.language as tl


@triton.jit
def _build_route(
    choices,
    weights,
    rows,
    probs,
    masked_weights,
    owned,
    order,
    elements: tl.constexpr,
    lower: tl.constexpr,
    upper: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < elements
    expert_id = tl.load(choices + offsets, valid, 0).to(tl.int32)
    probability = tl.load(weights + offsets, valid, 0)
    local = (expert_id >= lower) & (expert_id < upper)
    dest = tl.load(rows + offsets, valid & local, 0).to(tl.int32)
    tl.store(probs + dest, probability, valid & local)
    tl.store(masked_weights + offsets, tl.where(local, probability, 0.0), valid)
    tl.store(owned + offsets, local.to(tl.uint8), valid)
    first = offsets // 8 * 8
    rank = tl.full((block,), 0, tl.int32)
    for j in tl.static_range(8):
        other = tl.load(choices + first + j, valid, 0).to(tl.int32)
        rank = rank + (other < expert_id).to(tl.int32)
    tl.store(order + first + rank, offsets % 8, valid)


def build_route(topk_ids, topk_weights, mapping, row_count, first, last):
    assert topk_ids.ndim == 2 and topk_ids.shape[-1] == 8
    assert topk_ids.shape == topk_weights.shape and topk_weights.dtype == torch.float32
    assert topk_ids.is_contiguous() and topk_weights.is_contiguous() and mapping.is_contiguous()
    assert mapping.numel() == topk_ids.numel()
    probs = topk_weights.new_zeros((row_count, 1))
    masked_weights = torch.empty_like(topk_weights)
    owned = torch.empty_like(topk_ids, dtype=torch.uint8)
    order = torch.empty_like(topk_ids, dtype=torch.int32)
    width = 128
    n = topk_ids.numel()
    if n:
        _build_route[(triton.cdiv(n, width),)](
            topk_ids,
            topk_weights,
            mapping,
            probs,
            masked_weights,
            owned,
            order,
            n,
            first,
            last,
            width,
            sanitize_overflow=False,
        )
    return probs, masked_weights, owned, order
