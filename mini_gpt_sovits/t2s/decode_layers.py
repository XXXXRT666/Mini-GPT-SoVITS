# SPDX-License-Identifier: Apache-2.0
"""One decode step as a chain of dependent launches (decode.cu), two per layer: attention, then the MLP.

Each kernel lets the next one start at once, reads its weights and the committed KV cache, waits for the previous kernel, and only then touches what that kernel wrote. A kernel therefore finishes the previous one's block itself: it adds the summed update to the residual and normalizes before its own projection.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.utils.cuda_kernels import Kernel


HEADS, HEAD_DIM, WIDTH = 16, 32, 512
LOGIT_TILE, UNIT_TILE = 128, 64
GROUP_ROWS = 8
# note (XXXXRT666): past this many rows the Triton kernels are faster (H200: 1.19 against 1.40 ms a step at 128 rows).
MAX_DECODE_LAYER_ROWS = 64


@dataclass(frozen=True)
class Layout:
    """How a batch size is cut into blocks."""

    head_rows: int
    """Rows sharing one attention block."""
    window: int
    """Cached tokens a row holds in shared memory at a time, a multiple of 64."""
    groups: int
    """Groups of 8 rows in an MLP or head block."""


def layout(rows: int) -> Layout:
    """The fastest cut of each batch size at about 300 cached tokens a row (H200)."""
    if rows <= 4:
        return Layout(1, 512, 1)
    elif rows <= 16:
        return Layout(2, 512, 1)
    elif rows <= 32:
        return Layout(4, 320, 1)
    else:
        return Layout(4, 320, 4)


def supports_decode_layers(model: GPTSoVITSTextToSemanticModel) -> bool:
    """decode.cu has the shape of the released models built in."""
    config = model.config
    return (
        (config.num_attention_heads, config.head_dim, config.hidden_size) == (HEADS, HEAD_DIM, WIDTH)
        and model.layers[0].up_projection.out_features == 4 * WIDTH
        and model.position_table.dtype == torch.float16
    )


@functools.cache
def decode_kernel(name: str, *defines: str) -> Kernel:
    return Kernel("t2s/decode.cu", name, *defines)


@functools.cache
def sample_kernel() -> Kernel:
    return Kernel("t2s/sample.cu", "sample")


def pack_fragments(weight: torch.Tensor) -> torch.Tensor:
    """[M, K] FP16 to [M / 16, K / 16, 32, 8]: each lane reads its m16n8k16 fragment with one 16-byte load."""
    outputs, inputs = weight.shape
    weight = torch.nn.functional.pad(weight, (0, 0, 0, -outputs % 16))
    tiles = weight.view(-1, 16, inputs // 16, 16).permute(0, 2, 1, 3).reshape(-1, inputs // 16, 256)
    lane = torch.arange(32)
    group, quad = lane >> 2, lane & 3
    order = [
        (group + row) * 16 + quad * 2 + column for start in (0, 8) for row in (0, 8) for column in (start, start + 1)
    ]
    return tiles[:, :, torch.stack(order, 1).flatten().to(weight.device)].view(-1, inputs // 16, 32, 8).contiguous()


class DecodeLayers:
    """The packed weights of one model and the launches of a step."""

    def __init__(self, model: GPTSoVITSTextToSemanticModel) -> None:
        self.model = model
        self.qkv = [pack_fragments(layer.qkv_projection.weight) for layer in model.layers]
        self.output = [pack_fragments(layer.output_projection.weight) for layer in model.layers]
        self.up = [pack_fragments(layer.up_projection.weight) for layer in model.layers]
        self.down = [pack_fragments(layer.down_projection.weight) for layer in model.layers]
        self.head = pack_fragments(model.semantic_head.weight)

    def step(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        slots: torch.Tensor,
        pool_rows: torch.Tensor,
        pool: KVPool,
        logits: torch.Tensor,
    ) -> None:
        """Logits [rows, vocab] after tokens [rows], whose keys and values go to slots. lengths counts the new token. Pool rows past the KV table are padding: they read its last row and write nothing but slot zero."""
        model, layers, indices = self.model, self.model.layers, pool.req_to_token
        rows, vocabulary = logits.shape
        max_row = indices.shape[0] - 1
        cut = layout(rows)
        # note (XXXXRT666): one module for the whole step. A launch that follows a kernel of another module costs about 0.45 us more (H200).
        norm_rows = 1 << (rows - 1).bit_length() if rows <= 4 else GROUP_ROWS
        defines = f"RA={cut.head_rows}", f"PA={cut.window}", f"NT={cut.groups}", f"NR={norm_rows}"
        embed, attention, mlp, head = (decode_kernel(name, *defines) for name in ("embed", "attention", "mlp", "head"))
        padded = -(-rows // GROUP_ROWS) * GROUP_ROWS
        device = logits.device
        # note (XXXXRT666): the update of the last attention and MLP block, as fixed-point sums, for even and odd layers
        attention_sums, mlp_sums = torch.empty((2, 2, padded, WIDTH), dtype=torch.int32, device=device)
        hidden = torch.empty((4, padded, WIDTH), dtype=torch.float16, device=device)
        residual = torch.empty((padded, WIDTH), dtype=torch.float16, device=device)
        words = 4 * padded * WIDTH
        embed(
            (max(rows, -(-words // 1024)),),
            tokens,
            lengths,
            pool_rows,
            model.request_phone_counts,
            model.audio_embedding.weight,
            model.position_table,
            model.audio_position_alpha,
            residual,
            attention_sums,
            max_row,
            model.position_table.shape[0] - 1,
            rows,
            words,
        )
        mlp_rows = -(-rows // (GROUP_ROWS * cut.groups))
        scale = HEAD_DIM**-0.5 * math.log2(math.e)
        for index, layer in enumerate(layers):
            now, before = index % 2, (index + 1) % 2
            previous = layers[max(index - 1, 0)]
            norm = previous.feed_forward_norm
            attention(
                (HEADS, -(-rows // cut.head_rows)),
                residual,
                mlp_sums[before],
                previous.down_projection.bias,
                norm.weight,
                norm.bias,
                hidden[now],
                attention_sums[before],
                self.qkv[index],
                layer.qkv_projection.bias,
                int(index == 0),
                norm.eps,
                attention_sums[now],
                self.output[index],
                pool.get_key_buffer(index),
                pool.get_value_buffer(index),
                slots,
                pool_rows,
                lengths,
                indices,
                indices.stride(0),
                max_row,
                scale,
                rows,
            )
            norm = layer.attention_norm
            mlp(
                (layer.up_projection.out_features // UNIT_TILE, mlp_rows),
                hidden[now],
                attention_sums[now],
                layer.output_projection.bias,
                norm.weight,
                norm.bias,
                hidden[2 + now],
                mlp_sums[before],
                mlp_sums[now],
                self.up[index],
                layer.up_projection.bias,
                self.down[index],
                rows,
                norm.eps,
            )
            residual = hidden[2 + now]
        norm = layers[-1].feed_forward_norm
        head(
            (-(-vocabulary // LOGIT_TILE), mlp_rows),
            residual,
            mlp_sums[(len(layers) - 1) % 2],
            layers[-1].down_projection.bias,
            norm.weight,
            norm.bias,
            attention_sums[0],
            self.head,
            logits,
            vocabulary,
            rows,
            norm.eps,
        )
