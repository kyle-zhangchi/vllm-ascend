"""Batch independent single-query attention using the same paged BI FIA as FULL decode."""

from dataclasses import dataclass

import torch

KV_PAGE_SIZE = 128
TOKEN_WINDOW = 2147483647
ACTOR_QUERY_TILE_SIZE = 64
ACTOR_TILES_PER_CALL = 256


@dataclass
class QueryBatch:
    start: int
    stop: int
    block_table: torch.Tensor
    query_ends: list[int]
    kv_lengths: list[int]


def run_single_query_batches(query, key_cache, value_cache, batches, mask, scale, page_size, kv_heads, output):
    # Each tile retains the decode-compatible arithmetic, and the neighboring
    # output views let the operator write directly into the final packed output.
    import batch_invariant_ops  # noqa: F401

    fia = torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant_out
    empty_lse = output.new_empty((0,), dtype=torch.float32)
    for batch in batches:
        q = query[batch.start : batch.stop].contiguous()
        fia(
            query=q,
            key=key_cache,
            value=value_cache,
            atten_mask=mask,
            block_table=batch.block_table,
            input_layout="TND",
            block_size=page_size,
            actual_seq_lengths=batch.query_ends,
            actual_seq_lengths_kv=batch.kv_lengths,
            num_key_value_heads=kv_heads,
            num_heads=query.shape[1],
            pre_tokens=TOKEN_WINDOW,
            next_tokens=TOKEN_WINDOW,
            scale=scale,
            sparse_mode=3,
            attention_out=output[batch.start : batch.stop],
            softmax_lse=empty_lse,
        )
    return output


def make_actor_batches(offsets, device, page_size=KV_PAGE_SIZE):
    lengths = [right - left for left, right in zip(offsets[:-1], offsets[1:], strict=True)]
    if any(length <= 0 for length in lengths):
        raise ValueError("Actor packed sequences must be nonempty.")
    page_counts = [(length + page_size - 1) // page_size for length in lengths]
    max_pages = max(page_counts)
    table = []
    page_offset = 0
    padded_lengths = []
    for count in page_counts:
        table.append(list(range(page_offset, page_offset + count)) + [0] * (max_pages - count))
        padded_lengths.append(count * page_size)
        page_offset += count
    block_table = torch.tensor(table, dtype=torch.int32, device=device)
    from .tiled_batches import make_tiled_query_batches

    batches = [
        QueryBatch(*batch)
        for batch in make_tiled_query_batches(
            offsets[1:],
            lengths,
            block_table,
            offsets[-1],
            tile_q=ACTOR_QUERY_TILE_SIZE,
            tiles_per_call=ACTOR_TILES_PER_CALL,
        )
    ]
    return tuple(padded_lengths), batches


def pack_actor_kv(key, value, offsets, padded_lengths, page_size):
    def pack(states):
        # A request's pages are materialized once, then reused by all its query rows.
        padded = states.new_zeros((sum(padded_lengths), *states.shape[1:]))
        start = 0
        for left, right, width in zip(offsets[:-1], offsets[1:], padded_lengths, strict=True):
            padded[start : start + right - left].copy_(states[left:right])
            start += width
        return padded.reshape(-1, page_size, states.shape[1] * states.shape[2])

    return pack(key), pack(value)
