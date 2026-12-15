import torch


def make_tiled_query_batches(query_ends, kv_lengths, block_table, actual_tokens, tile_q=32, tiles_per_call=16):
    if len(kv_lengths) < len(query_ends) or block_table.shape[0] < len(query_ends):
        raise ValueError("Missing request metadata for multi-query paging.")
    pieces = []
    start = 0
    for request, end in enumerate(query_ends):
        if end < start:
            raise ValueError("Query offsets must be monotonic.")
        past = kv_lengths[request] - (end - start)
        if past < 0:
            raise ValueError("KV length is shorter than the current query span.")
        real_end = min(end, actual_tokens)
        for lo in range(start, real_end, tile_q):
            hi = min(lo + tile_q, real_end)
            pieces.append((lo, hi, request, past + hi - start))
        start = end
        if start >= actual_tokens:
            break
    if actual_tokens and (not pieces or pieces[-1][1] != actual_tokens):
        raise ValueError("Query metadata does not cover all input tokens.")
    for i in range(0, len(pieces), tiles_per_call):
        group = pieces[i : i + tiles_per_call]
        begin = group[0][0]
        indices = torch.tensor([item[2] for item in group], dtype=torch.long, device=block_table.device)
        yield (
            begin,
            group[-1][1],
            block_table.index_select(0, indices),
            [item[1] - begin for item in group],
            [item[3] for item in group],
        )
