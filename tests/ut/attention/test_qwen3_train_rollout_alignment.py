# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the paged KV metadata used by aligned prefill."""

import torch

from vllm_ascend.attention.tiled_batches import make_tiled_query_batches


def test_prefill_tiles_keep_request_pages_and_cached_prefix_lengths():
    block_tables = torch.tensor([[4, 5], [8, 9]], dtype=torch.int32)
    tiles = list(make_tiled_query_batches([3, 5], [7, 2], block_tables, actual_tokens=5, tile_q=2, tiles_per_call=2))
    assert len(tiles) == 2
    start, stop, blocks, query_ends, kv_lengths = tiles[0]
    assert (start, stop, query_ends, kv_lengths) == (0, 3, [2, 3], [6, 7])
    torch.testing.assert_close(blocks, block_tables[[0, 0]])
    start, stop, blocks, query_ends, kv_lengths = tiles[1]
    assert (start, stop, query_ends, kv_lengths) == (3, 5, [2], [2])
    torch.testing.assert_close(blocks, block_tables[[1]])
