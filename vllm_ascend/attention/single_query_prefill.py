"""Apply native decode arithmetic to prefill, including cached and mixed batches."""

from .bf16_paged_attention import QueryBatch, run_single_query_batches
from .tiled_batches import make_tiled_query_batches


def run_eager_prefill(impl, query, metadata, output):
    if not metadata.causal or impl.sliding_window is not None or impl.use_bnsd_kv_cache:
        raise ValueError("BF16 alignment requires causal MHA/GQA with NHD paged KV.")
    key, value, page_size = impl._get_kv_cache_view(impl.key_cache, impl.value_cache)
    actual = metadata.num_actual_tokens
    batches = getattr(metadata, "_aligned_single_query_batches", None)
    if batches is None:
        batches = [
            QueryBatch(*batch)
            for batch in make_tiled_query_batches(
                metadata.actual_seq_lengths_q,
                metadata.seq_lens_list,
                metadata.block_tables,
                actual,
                tile_q=64,
                tiles_per_call=16,
            )
        ]
        metadata._aligned_single_query_batches = batches
    run_single_query_batches(
        query,
        key,
        value,
        batches,
        metadata.attn_mask,
        impl.scale,
        page_size,
        impl.num_kv_heads,
        output,
    )
    if actual < len(query):
        output[actual : len(query)].zero_()

    return output
