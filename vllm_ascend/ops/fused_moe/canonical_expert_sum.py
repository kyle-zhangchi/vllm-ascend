"""Apply the native ordered FP32 fold across both contiguous EP expert ranges."""

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_ep_group, get_tp_group

from .ordered_carry_triton import fold_mapped


def reduce_by_expert_id(expert_outputs, metadata):
    ep = get_ep_group()
    order = metadata.expert_id_slot_order.contiguous()
    rows, experts_per_token = order.shape
    hidden = expert_outputs.shape[-1]
    shape = (*metadata.restore_shape[:-1], hidden)
    assert ep.world_size == get_tp_group().world_size == 2 and experts_per_token == 8

    source = expert_outputs.contiguous()
    mapping = metadata.expanded_row_idx.contiguous()
    local = metadata.local_expert_mask.contiguous()
    is_lower_range = ep.rank_in_group == 0

    # With contiguous EP placement every active slot from rank 0 precedes rank 1
    # in expert-ID order. Only the FP32 accumulator crosses to the second rank.
    if is_lower_range:
        first = fold_mapped(source, order, mapping, local)
    else:
        first = torch.zeros((rows, hidden), dtype=torch.float32, device=source.device)
    carry = tensor_model_parallel_all_reduce(first)
    if is_lower_range:
        finished = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=source.device)
    else:
        finished = fold_mapped(source, order, mapping, local, carry, dtype=torch.bfloat16)
    return tensor_model_parallel_all_reduce(finished).reshape(shape)
