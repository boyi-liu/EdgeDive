"""One CUDA kernel for Q/K rotation, FP32 intermediates and the output cast."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    qkv,
    cos,
    sin,
    out,
    ROWS: tl.constexpr,
    HIDDEN: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < ROWS * HIDDEN
    row, column = idx // HIDDEN, idx % HIDDEN
    channel = column % DIM
    pair = tl.where(channel < DIM // 2, column + DIM // 2, column - DIM // 2)
    angle = row * DIM + channel
    c = tl.load(cos + angle, mask=valid, other=0).to(tl.float32)
    s = tl.load(sin + angle, mask=valid, other=0).to(tl.float32)
    for part in tl.static_range(2):
        base = row * (3 * HIDDEN) + part * HIDDEN
        x = tl.load(qkv + base + column, mask=valid, other=0).to(tl.float32)
        y = tl.load(qkv + base + pair, mask=valid, other=0).to(tl.float32)
        rotated = tl.where(channel < DIM // 2, -y, y)
        tl.store(out + part * ROWS * HIDDEN + idx, x * c + rotated * s, mask=valid)


def fused_rotation(qkv, cos, sin, heads):
    rows, width = qkv.shape
    hidden = width // 3
    dim = hidden // heads
    if (
        not qkv.is_cuda
        or qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not qkv.is_contiguous()
        or dim % 2
        or rows < 1
        or dim < 2
        or 3 * heads * dim != width
        or any(
            p.shape != (rows, dim) or not p.is_contiguous() or p.device != qkv.device
            for p in (cos, sin)
        )
    ):
        raise ValueError("expected contiguous CUDA QKV and matching rotary tables")
    out = qkv.new_empty((2, rows, heads, dim))
    # Eager rotation rounds the two FP32 products before the sum. Do not
    # contract them into an FMA. Check equality again on the actual encoder.
    with torch.cuda.device(qkv.device):
        _rotate[(triton.cdiv(rows * hidden, 512),)](
            qkv,
            cos,
            sin,
            out,
            rows,
            hidden,
            dim,
            512,
            enable_fp_fusion=False,
        )
    return out[0], out[1]
