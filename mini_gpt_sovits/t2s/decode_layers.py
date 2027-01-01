# SPDX-License-Identifier: Apache-2.0
"""One decode step as a chain of launches (decode.cu), two per layer: attention, then the MLP.

With programmatic dependent launch, each kernel lets the next one start at once, reads its weights and the committed KV cache, waits for the previous kernel, and only then touches what that kernel wrote. Without it, each kernel brings the weights of the next one to the L2 cache. Either way a kernel finishes the previous one's block itself: it adds the summed update to the residual and normalizes before its own projection.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from mini_gpt_sovits.cuda_kernels.launcher import Kernel, Target, kernel_target, pack_fragments, processor_count
from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel


HEADS, HEAD_DIM, WIDTH, HIDDEN_UNITS, BERT_FEATURES = 16, 32, 512, 2048, 1024
LOGIT_TILE = 128
GROUP_ROWS = 8
TABLE_HEAD = 8  # HEAD of decode.cu
# note (XXXXRT666): the layouts are measured up to this many rows, where a step takes 20% less than with the Triton kernels on an H200, 17% less on a 5090 and as much on a 4090.
MAX_DECODE_LAYER_ROWS = 128


@dataclass(frozen=True)
class Layout:
    """How a batch size is cut into blocks."""

    head_rows: int
    """Rows sharing one attention block."""
    window: int
    """Cached tokens a row holds in shared memory at a time, a multiple of 64, or none if they go straight to registers."""
    groups: int
    """Groups of 8 rows in an MLP or head block."""
    units: int
    """Units of the hidden layer in an MLP block."""
    heads: int = 1
    """Heads sharing one attention block, more than one only without a window."""


def attention_window(head_rows: int, target: Target) -> int:
    """Whole windows of 512 tokens as long as shared memory has room for them."""
    if not target.dependent:
        return 0
    elif target.large_shared:
        return 320 if head_rows == 4 else 512
    else:
        return 512 // head_rows


def layout(rows: int, target: Target, processors: int) -> Layout:
    """Cut a batch into about as many blocks as there are SMs, or fewer where blocks that share more of their reads were faster. Measured at about 300 cached tokens a row on an H200, a 4090, a 4060 Ti, a 5090 and a 5060 Ti. Other GPUs follow the same rules."""
    row_groups = -(-rows // GROUP_ROWS)
    is_geforce_50 = target.dependent and not target.large_shared
    # note (XXXXRT666): on a 5090 larger blocks are up to 6% faster as soon as small ones keep about two thirds of the SMs busy (8 and 32 rows).
    crowd = processors * 2 // 3 if is_geforce_50 else processors
    # note (XXXXRT666): the logits of four groups would take more than the 99 KB of shared memory that a GeForce GPU has for a block.
    groups = 2 if row_groups > 1 and row_groups * HIDDEN_UNITS // 64 > crowd else 1
    # note (XXXXRT666): on a 4090 a block for every other SM was the fastest up to 32 rows.
    most_blocks = processors if target.dependent else processors // 2
    if rows > 4 and HEADS * -(-rows // 4) > most_blocks:
        # note (XXXXRT666): reading the KV cache is most of a step now. Straight to registers it is faster than through windows, and with two heads a block it takes 9% less time on an H200 and 17% less on a 4090, but 2% to 7% more on a 5090. A 5060 Ti, whose 36 SMs have more than three such blocks each from 32 rows on, takes 4% to 6% less with two.
        heads = 1 if is_geforce_50 and 2 * HEADS * -(-rows // 4) <= 7 * processors else 2
        head_rows = 8 if heads == 2 and HEADS // 2 * -(-rows // 4) >= processors else 4
        return Layout(head_rows, 0, groups, 64, heads)
    elif not target.dependent:
        # note (XXXXRT666): blocks of half the hidden units were faster for one group of rows.
        spreads = row_groups == 1 and HIDDEN_UNITS // 32 <= processors
        head_rows, units = 1, 32 if spreads else 64
    elif target.large_shared:
        # note (XXXXRT666): two rows with whole windows a block beat one row on the H200 as soon as one row a block keeps more than half of the SMs busy.
        head_rows, units = 2 if rows > 1 and HEADS * rows > processors // 2 else 1, 64
    else:
        # note (XXXXRT666): sharing a block costs two rows 10% on a 5060 Ti, which has an SM for each head of both.
        head_rows, units = 2 if 2 < rows <= GROUP_ROWS and HEADS * rows > crowd else 1, 64
    while head_rows < rows and HEADS * -(-rows // head_rows) > most_blocks:
        head_rows *= 2
    return Layout(head_rows, attention_window(head_rows, target), groups, units)


def kernel_defines(rows: int, cut: Layout) -> tuple[str, ...]:
    """The macros of decode.cu for this many rows. All kernels of a step take the same ones, so that they are in one module: a launch that follows a kernel of another module costs about 0.45 us more (H200)."""
    norm_rows = 1 << (rows - 1).bit_length() if rows <= 4 else GROUP_ROWS
    return (
        f"RA={cut.head_rows}",
        f"PA={cut.window}",
        f"NT={cut.groups}",
        f"NR={norm_rows}",
        f"UT={cut.units}",
        f"HB={cut.heads}",
    )


def supports_decode_layers(model: GPTSoVITSTextToSemanticModel) -> bool:
    """decode.cu and rows.cu have the shape of the released models built in."""
    config = model.config
    return (
        (config.num_attention_heads, config.head_dim, config.hidden_size) == (HEADS, HEAD_DIM, WIDTH)
        and model.layers[0].up_projection.out_features == HIDDEN_UNITS
        and model.bert_projection.in_features == BERT_FEATURES
        and model.position_table.dtype == torch.float16
    )


@functools.cache
def decode_kernel(name: str, *defines: str) -> Kernel:
    return Kernel("decode.cu", name, *defines)


@functools.cache
def sample_kernel() -> Kernel:
    return Kernel("sample.cu", "sample")


def pack_together(*layers: torch.nn.Linear) -> tuple[torch.Tensor, ...]:
    """The fragments of each layer, one after the other in one allocation."""
    packed = [pack_fragments(layer.weight) for layer in layers]
    whole = torch.cat([fragments.flatten(0, 1) for fragments in packed])
    parts = whole.split([fragments.shape[0] * fragments.shape[1] for fragments in packed])
    return tuple(part.view_as(fragments) for part, fragments in zip(parts, packed, strict=True))


class DecodeLayers:
    """The packed weights of one model and the launches of a step."""

    def __init__(self, model: GPTSoVITSTextToSemanticModel) -> None:
        self.model = model
        self.target, self.processors = kernel_target(), processor_count()
        # note (XXXXRT666): bytes of the next kernel's weights. All of them are up to 3% slower on an H200, and the L2 cache of the 30 series has only 2 to 6 MB.
        self.prefetch_limit = 1 << 20
        # note (XXXXRT666): the weights of one kernel lie together, so that the kernel before it can prefetch them as one range.
        self.attention = [pack_together(layer.qkv_projection, layer.output_projection) for layer in model.layers]
        self.mlp = [pack_together(layer.up_projection, layer.down_projection) for layer in model.layers]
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
        cut = layout(rows, self.target, self.processors)
        defines = kernel_defines(rows, cut)
        embed, attention, mlp, head = (decode_kernel(name, *defines) for name in ("embed", "attention", "mlp", "head"))
        padded = -(-rows // GROUP_ROWS) * GROUP_ROWS
        device = logits.device
        # note (XXXXRT666): the update of the last attention and MLP block, as fixed-point sums, for even and odd layers
        attention_sums, mlp_sums = torch.empty((2, 2, padded, WIDTH), dtype=torch.int32, device=device)
        hidden = torch.empty((4, padded, WIDTH), dtype=torch.float16, device=device)
        residual = torch.empty((padded, WIDTH), dtype=torch.float16, device=device)
        words = 4 * padded * WIDTH
        line = TABLE_HEAD + indices.stride(0)
        cached = torch.empty((1 if self.target.dependent else rows, line), dtype=torch.int32, device=device)
        embed(
            (max(rows, -(-words // 1024)),),
            tokens,
            lengths,
            pool_rows,
            slots,
            indices,
            indices.stride(0),
            model.request_phone_counts,
            model.audio_embedding.weight,
            model.position_table,
            model.audio_position_alpha,
            residual,
            attention_sums,
            cached,
            max_row,
            model.position_table.shape[0] - 1,
            rows,
            words,
        )
        row_blocks, mlp_rows = -(-rows // cut.head_rows), -(-rows // (GROUP_ROWS * cut.groups))
        scale = HEAD_DIM**-0.5 * math.log2(math.e)
        for index, layer in enumerate(layers):
            now, before = index % 2, (index + 1) % 2
            previous = layers[max(index - 1, 0)]
            norm = previous.feed_forward_norm
            qkv, output = self.attention[index]
            up, down = self.mlp[index]
            attention(
                (row_blocks, HEADS) if cut.window else (HEADS // cut.heads, row_blocks),
                residual,
                mlp_sums[before],
                previous.down_projection.bias,
                norm.weight,
                norm.bias,
                hidden[now],
                attention_sums[before],
                qkv,
                layer.qkv_projection.bias,
                int(index == 0),
                norm.eps,
                attention_sums[now],
                output,
                pool.get_key_buffer(index),
                pool.get_value_buffer(index),
                *(
                    (slots, pool_rows, lengths, indices, indices.stride(0), max_row, scale, rows)
                    if self.target.dependent
                    else (cached, line, scale, rows, up, min(up.nbytes + down.nbytes, self.prefetch_limit))
                ),
            )
            norm = layer.attention_norm
            following = self.attention[index + 1] if index + 1 < len(layers) else (self.head,)
            mlp(
                (mlp_rows, HIDDEN_UNITS // cut.units),
                hidden[now],
                attention_sums[now],
                layer.output_projection.bias,
                norm.weight,
                norm.bias,
                hidden[2 + now],
                mlp_sums[before],
                mlp_sums[now],
                up,
                layer.up_projection.bias,
                down,
                rows,
                norm.eps,
                following[0],
                min(sum(weight.nbytes for weight in following), self.prefetch_limit),
            )
            residual = hidden[2 + now]
        norm = layers[-1].feed_forward_norm
        head(
            (mlp_rows, -(-vocabulary // LOGIT_TILE)),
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
