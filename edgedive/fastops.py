"""Static SDPA layouts for the frozen Qwen2.5-VL vision tower."""

import torch
from torch.nn import functional as F


def attention(attn, hidden, lengths, pos, fused):
    """Consume host lengths directly. Keep each attention span independent."""
    qkv = attn.qkv(hidden)
    rows = len(hidden)
    heads = attn.num_heads
    q, k, v = qkv.view(rows, 3, heads, -1).unbind(1)
    if fused:
        from .rotary import fused_rotation

        q, k = fused_rotation(qkv, *pos, heads)
    else:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

        q, k = apply_rotary_pos_emb_vision(q, k, *pos)
    chunks = [x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for x in (q, k, v)]
    parts = [
        F.scaled_dot_product_attention(a, b, c, scale=attn.scaling).transpose(1, 2)
        for a, b, c in zip(*chunks, strict=True)
    ]
    return attn.proj(torch.cat(parts, dim=1).reshape(rows, -1))


def blocks(vision, state, start, end, lengths, pos, fused, down_rows=None):
    for i in range(start, end):
        block = vision.blocks[i]
        spans = (len(state),) if i in vision.fullatt_block_indexes else lengths
        state = state + attention(block.attn, block.norm1(state), spans, pos, fused)
        x = block.norm2(state)
        mlp = block.mlp
        if down_rows is None:
            update = mlp(x)
        else:
            gated = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            update = mlp.down_proj(F.pad(gated, (0, 0, 0, down_rows - len(x))))[: len(x)]
        state = state + update
    return state


class Replay:
    """A single fixed-shape, serial CUDA graph with an owned input buffer."""

    def __init__(self, fn, example):
        self.buffer = example.clone()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(example.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn(self.buffer)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = fn(self.buffer)

    def __call__(self, x):
        if (x.shape, x.dtype, x.device) != (
            self.buffer.shape,
            self.buffer.dtype,
            self.buffer.device,
        ):
            raise ValueError("CUDA graph input changed")
        with torch.cuda.device(x.device):
            self.buffer.copy_(x)
            self.graph.replay()
            return self.output.clone()
