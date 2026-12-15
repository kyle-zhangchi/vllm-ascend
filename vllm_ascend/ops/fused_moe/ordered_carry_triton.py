"""Fixed-order vector accumulation for existing top-8 BF16 expert slots."""

import torch
import triton
import triton.language as tl

TOP_K = 8


@triton.jit
def _fold_packed(src, out, hidden: tl.constexpr, width: tl.constexpr, chunks: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // chunks
    cols = (pid % chunks) * width + tl.arange(0, width)
    in_bounds = cols < hidden
    base = row * 8 * hidden + cols
    acc = tl.full((width,), 0, tl.float32)
    for slot in range(8):
        value = tl.load(src + base + slot * hidden, in_bounds, other=0).to(tl.float32)
        acc = acc + value
    tl.store(out + row * hidden + cols, acc, in_bounds)


@triton.jit
def _fold_mapped(
    src,
    order,
    mapping,
    local,
    carry,
    out,
    hidden: tl.constexpr,
    width: tl.constexpr,
    chunks: tl.constexpr,
    use_carry: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // chunks
    cols = (pid % chunks) * width + tl.arange(0, width)
    in_bounds = cols < hidden
    acc = tl.full((width,), 0, tl.float32)
    if use_carry:
        acc = tl.load(carry + row * hidden + cols, in_bounds, other=0)
    raw_mask = local.to(tl.pointer_type(tl.uint8))
    for slot in range(8):
        source_slot = row * 8 + tl.load(order + row * 8 + slot).to(tl.int32)
        owned = tl.load(raw_mask + source_slot) != 0
        source_row = tl.load(mapping + source_slot, owned, other=0).to(tl.int32)
        value = tl.load(src + source_row * hidden + cols, in_bounds & owned, other=0).to(tl.float32)
        acc = acc + value
    tl.store(out + row * hidden + cols, acc, in_bounds)


def _shape(rows, hidden):
    width = 512 if rows <= 16 else 1024
    return width, triton.cdiv(hidden, width)


def fold_packed(slots, dtype=torch.bfloat16):
    assert slots.ndim == 3 and slots.shape[1] == TOP_K and slots.dtype == torch.bfloat16
    assert slots.is_contiguous()
    n, _, hidden = slots.shape
    out = slots.new_empty((n, hidden), dtype=dtype)
    width, chunks = _shape(n, hidden)
    if n:
        _fold_packed[(n * chunks,)](slots, out, hidden, width, chunks, sanitize_overflow=False)
    return out


def fold_mapped(src, order, mapping, local, carry=None, dtype=torch.float32):
    n, k = order.shape
    assert k == TOP_K and src.dtype == torch.bfloat16
    assert all(x.is_contiguous() for x in (src, order, mapping, local))
    hidden = src.shape[-1]
    out = src.new_empty((n, hidden), dtype=dtype)
    if carry is not None:
        assert carry.shape == out.shape and carry.dtype == torch.float32 and carry.is_contiguous()
    width, chunks = _shape(n, hidden)
    if n:
        _fold_mapped[(n * chunks,)](
            src,
            order,
            mapping,
            local,
            carry if carry is not None else out,
            out,
            hidden,
            width,
            chunks,
            carry is not None,
            sanitize_overflow=False,
        )
    return out
