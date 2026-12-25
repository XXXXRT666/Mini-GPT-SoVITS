# SPDX-License-Identifier: Apache-2.0
"""The V2 Pro prior and inverse flow as one chain of launches (conv.cu, attention.cu) over channels-last FP16 states."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F

from mini_gpt_sovits import nn
from mini_gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE
from mini_gpt_sovits.sovits.conv import Convolution, Tile, weight_and_bias
from mini_gpt_sovits.utils.cuda_kernels import Kernel, kernel_target


if TYPE_CHECKING:
    from mini_gpt_sovits.sovits.decoder import ResidualCouplingLayer
    from mini_gpt_sovits.sovits.synthesizer import ContentBatch, SoVITSSynthesizer
    from mini_gpt_sovits.sovits.text_encoder import (
        ChannelLayerNorm,
        MultiHeadAttention,
        RelativePositionTransformer,
        TextEncoder,
    )


ATTENTION_QUERIES = 32
ATTENTION_WINDOW = 112  # keys in shared memory at a time where a block cannot have all of them
EMBED_PIECES = 256
# note (XXXXRT666): a row past offset 4 pads the learned relative keys and values, which attention.cu reads 16 at a time.
RELATIVE_ROWS = 16
QKV_TILE = Tile(1, 1, channel_tiles=12, ahead=12, ring=1)
OUTPUT_TILE = Tile(1, 1, channel_tiles=6, ahead=12, ring=1)
UP_TILE = Tile(1, 1, channel_tiles=6, ahead=12, ring=3)
DOWN_TILE = Tile(1, 1, channel_tiles=2, ahead=12, ring=12)
PRE_TILE = Tile(1, 1, channel_tiles=12, ahead=6, ring=1)
GATE_TILE = Tile(1, 1, channel_tiles=6, ahead=12, ring=5)
SHIFT_TILE = Tile(1, 1, channel_tiles=3, ahead=12, ring=4)
FUSE_TILE = Tile(1, 1, channel_tiles=6, ahead=11, ring=4)


@functools.cache
def attention_kernel(name: str, *defines: str) -> Kernel:
    return Kernel("sovits/attention.cu", name, *defines)


def fp16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.float16).contiguous()


def linear_map(layer: nn.Conv1d) -> tuple[torch.Tensor, torch.Tensor]:
    """A pointwise convolution as its matrix [out, in] and bias."""
    weight, bias = weight_and_bias(layer)
    return weight[:, :, 0], bias


class Attention:
    """Attention over whole rows, with learned relative keys and values when relative is given."""

    def __init__(self, dim: int, keys: int, relative: tuple[torch.Tensor, torch.Tensor] | None) -> None:
        self.scale = 1 / math.sqrt(dim)
        keys = keys if kernel_target().large_shared else min(keys, ATTENTION_WINDOW)
        self.kernel = attention_kernel("attention", f"DIM={dim}", f"KEYS={keys}", f"REL={int(relative is not None)}")
        self.relative = [
            fp16(F.pad(offsets[0], (0, 0, 0, RELATIVE_ROWS - offsets.shape[1]))) for offsets in relative or ()
        ]

    def __call__(
        self,
        heads: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor,
        query_lengths: torch.Tensor,
        key_lengths: torch.Tensor,
    ) -> None:
        rows, queries = query.shape[:2]
        self.kernel(
            (-(-queries // ATTENTION_QUERIES), heads, rows),
            query,
            key,
            value,
            *(self.relative or (query, query)),
            out,
            query_lengths,
            key_lengths,
            queries,
            key.shape[1],
            query.stride(1),
            key.stride(1),
            out.stride(1),
            self.scale,
        )


@dataclass(frozen=True)
class Residual:
    """A state whose residual block is not closed yet: the layer norm of value + update, which the kernel that reads it next takes itself. Without an update, the value."""

    value: torch.Tensor
    update: torch.Tensor | None = None


class Reader:
    """A convolution that closes the residual block before it."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        tile: Tile,
        norm: ChannelLayerNorm | None,
        left: int = 0,
        activate: bool = False,
        finish: Literal["PLAIN", "SAMPLE"] = "PLAIN",
    ) -> None:
        self.convolution = Convolution(
            weight,
            bias,
            tile=tile,
            left=left,
            activate=activate,
            finish=finish,
            norm=None if norm is None else (norm.gamma, norm.beta),
        )

    def __call__(
        self,
        state: Residual,
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        **options: Any,
    ) -> None:
        """Write the convolution to out and the closed state to kept."""
        sources = [state.value] if state.update is None else [state.update, state.value]
        self.convolution(sources, out, lengths, kept=kept, **options)


class EncoderLayer:
    """Relative self-attention and a convolutional feed-forward block, each normalized after its residual."""

    def __init__(self, encoder: RelativePositionTransformer, index: int, keys: int) -> None:
        attention: MultiHeadAttention = encoder.attn_layers[index]
        up, down = encoder.ffn_layers[index].conv_1, encoder.ffn_layers[index].conv_2
        weights, biases = zip(
            *map(weight_and_bias, (attention.conv_q, attention.conv_k, attention.conv_v)), strict=True
        )
        self.heads = attention.head_count
        self.qkv = Reader(
            torch.cat(weights),
            torch.cat(biases),
            tile=QKV_TILE,
            norm=encoder.norm_layers_2[index - 1] if index else None,
        )
        self.attention = Attention(attention.head_channels, keys, (attention.emb_rel_k, attention.emb_rel_v))
        self.output = Convolution(attention.conv_o.weight, attention.conv_o.bias, tile=OUTPUT_TILE)
        self.up = Reader(
            *weight_and_bias(up), left=up.padding[0], tile=UP_TILE, norm=encoder.norm_layers_1[index], activate=True
        )
        self.down = Convolution(down.weight, down.bias, left=down.padding[0], tile=DOWN_TILE)

    def __call__(self, state: Residual, lengths: torch.Tensor) -> Residual:
        rows, frames, channels = state.value.shape
        new = functools.partial(state.value.new_empty, rows, frames)
        if state.update is None:
            closed = state.value
            kept = None
        else:
            closed = kept = new(channels)
        qkv, mixed, attended = new(3 * channels), new(channels), new(channels)
        self.qkv(state, qkv, lengths, kept=kept)
        query, key, value = qkv.split(channels, 2)
        self.attention(self.heads, query, key, value, mixed, lengths, lengths)
        self.output([mixed], attended, lengths)
        wide, middle, update = new(self.up.convolution.outputs), new(channels), new(channels)
        self.up(Residual(closed, attended), wide, lengths, kept=middle, slope_out=0.0)
        self.down([wide], update, lengths)
        return Residual(middle, update)


class Coupling:
    """One coupling of the inverse flow. The skip outputs of all WaveNet layers and the final projection are one linear map, and channel flips are folded into the weights."""

    def __init__(self, coupling: ResidualCouplingLayer, *, flipped: bool) -> None:
        net = coupling.enc
        self.channels = channels = net.hidden_channels
        self.pre = Convolution(
            coupling.pre.weight.flip(1) if flipped else coupling.pre.weight, coupling.pre.bias, tile=PRE_TILE
        )
        self.gates = [
            Convolution(layer.weight, layer.bias, left=layer.padding[0], tile=GATE_TILE, finish="GATE")
            for layer in net.in_layers
        ]
        self.residuals = [
            Convolution(weight[:channels], bias[:channels], tile=OUTPUT_TILE, residual=True)
            for weight, bias in map(weight_and_bias, net.res_skip_layers[:-1])
        ]
        post, post_bias = linear_map(coupling.post)
        skips, skip_biases = zip(*map(linear_map, net.res_skip_layers), strict=True)
        shift = torch.cat([post @ skip[-channels:] for skip in skips], 1)
        bias = post_bias + post @ torch.stack([skip_bias[-channels:] for skip_bias in skip_biases]).sum(0)
        if flipped:
            shift, bias = shift.flip(0), bias.flip(0)
        else:
            pass
        self.shift = Convolution(-shift.unsqueeze(-1), -bias, tile=SHIFT_TILE, residual=True)

    def __call__(
        self, source: torch.Tensor, target: torch.Tensor, conditioning: torch.Tensor, lengths: torch.Tensor
    ) -> None:
        """Shift target in place by a function of source. conditioning is [rows, layers * 2 * channels]."""
        rows, frames, _ = source.shape
        channels = self.channels
        hidden = source.new_empty(rows, frames, channels)
        gated = source.new_empty(rows, frames, channels * len(self.gates))
        self.pre([source], hidden, lengths)
        for index, gate in enumerate(self.gates):
            activations = gated[:, :, index * channels : (index + 1) * channels]
            gate([hidden], activations, lengths, extra=conditioning[:, index * 2 * channels :])
            if index < len(self.residuals):
                self.residuals[index]([activations], hidden, lengths, residual=hidden)
            else:
                pass
        self.shift([gated], target, lengths, residual=target)


class ContentChain:
    """Semantic codes and phones to the last states of the text encoder. Consecutive pointwise maps are multiplied together ahead of time."""

    @torch.no_grad()
    def __init__(self, encoder: TextEncoder, codebook: torch.Tensor, *, frames: int, phones: int) -> None:
        content_projection, content_bias = linear_map(encoder.ssl_proj)
        self.channels = content_projection.shape[0]
        self.content_table = fp16(codebook @ content_projection.T + content_bias)
        self.phone_table = fp16(encoder.text_embedding.weight)
        self.content_layers, self.phone_layers, self.output_layers = (
            [EncoderLayer(stack, index, keys) for index in range(len(stack.attn_layers))]
            for stack, keys in (
                (encoder.encoder_ssl, frames),
                (encoder.encoder_text, phones),
                (encoder.encoder2, frames),
            )
        )
        fusion, attention = encoder.mrte, encoder.mrte.cross_attention
        content, content_bias = linear_map(fusion.c_pre)
        text, text_bias = linear_map(fusion.text_pre)
        query, query_bias = linear_map(attention.conv_q)
        key, key_bias = linear_map(attention.conv_k)
        value, value_bias = linear_map(attention.conv_v)
        output, output_bias = linear_map(attention.conv_o)
        back, back_bias = linear_map(fusion.c_post)
        self.heads, self.width = attention.head_count, content.shape[0]
        self.query = Reader(
            (query @ content).unsqueeze(-1),
            query_bias + query @ content_bias,
            tile=QKV_TILE,
            norm=encoder.encoder_ssl.norm_layers_2[-1],
        )
        self.memory = Reader(
            (torch.cat([key, value]) @ text).unsqueeze(-1),
            torch.cat([key_bias, value_bias]) + torch.cat([key, value]) @ text_bias,
            tile=QKV_TILE,
            norm=encoder.encoder_text.norm_layers_2[-1],
        )
        self.cross_attention = Attention(attention.head_channels, phones, None)
        self.timbre_weight = back
        self.timbre_bias = back_bias + back @ (output_bias + content_bias)
        self.fuse = Convolution(torch.cat([back @ output, back @ content], 1).unsqueeze(-1), None, tile=FUSE_TILE)

    def fusion_bias(self, timbre: torch.Tensor) -> torch.Tensor:
        """The bias [rows, channels] that a reference's timbre [rows, 512] gives the fused projection."""
        return fp16(timbre @ self.timbre_weight.T + self.timbre_bias)

    def look_up(self, ids: torch.Tensor, table: torch.Tensor, frames: int) -> torch.Tensor:
        """Entries of ids [rows, count], each repeated to fill frames."""
        rows, count = ids.shape
        out = table.new_empty(rows, frames, self.channels)
        grid = -(-frames * self.channels // 8 // EMBED_PIECES), rows
        attention_kernel("embed")(grid, ids, table, out, frames, frames // count, self.channels, self.channels)
        return out

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> Residual:
        """Codes [rows, frames / 2] and phones [rows, phones] to states [rows, frames, channels] before their last norm."""
        rows, frames = codes.shape[0], codes.shape[1] * SEMANTIC_FRAME_STRIDE
        new = functools.partial(self.phone_table.new_empty, rows)
        contents = Residual(self.look_up(codes, self.content_table, frames))
        texts = Residual(self.look_up(phones, self.phone_table, phones.shape[1]))
        for layer in self.content_layers:
            contents = layer(contents, frame_lengths)
        for layer in self.phone_layers:
            texts = layer(texts, phone_lengths)
        query, memory = new(frames, self.width), new(phones.shape[1], 2 * self.width)
        fused = new(frames, self.width + self.channels)
        attended, content = fused.split((self.width, self.channels), 2)
        self.query(contents, query, frame_lengths, kept=content)
        self.memory(texts, memory, phone_lengths)
        key, value = memory.split(self.width, 2)
        self.cross_attention(self.heads, query, key, value, attended, frame_lengths, phone_lengths)
        hidden = new(frames, self.channels)
        self.fuse([fused], hidden, frame_lengths, bias=fusion_bias)
        states = Residual(hidden)
        for layer in self.output_layers:
            states = layer(states, frame_lengths)
        return states


class PriorChain:
    """Semantic codes, phones and noise to the generator's latent."""

    @torch.no_grad()
    def __init__(self, model: SoVITSSynthesizer, *, frames: int, phones: int) -> None:
        encoder = model.enc_p
        self.channels = model.config.inter_channels
        voice = encoder.ssl_proj.weight.new_zeros(1, model.config.gin_channels, 1)
        self.conditioning_shape = model.flow.condition(voice).shape[1:3]
        self.content = ContentChain(encoder, model.quantizer.codebook, frames=frames, phones=phones)
        assert encoder.proj is not None
        self.sample = Reader(
            *weight_and_bias(encoder.proj),
            tile=OUTPUT_TILE,
            norm=encoder.encoder2.norm_layers_2[-1],
            finish="SAMPLE",
        )
        self.couplings = [
            Coupling(coupling, flipped=index % 2 == 0) for index, coupling in enumerate(reversed(model.flow.flows[::2]))
        ]

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        conditioning: torch.Tensor,
        noise: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Codes [rows, frames / 2], phones [rows, phones], conditioning [rows, couplings, layers * 2 * channels] and scaled noise [rows, frames, channels] to the latent [rows, frames, channels]."""
        states = self.content(codes, phones, fusion_bias, frame_lengths, phone_lengths)
        latent = torch.empty_like(noise)
        self.sample(states, latent, frame_lengths, extra=noise)
        first, second = latent.chunk(2, 2)
        for index, coupling in enumerate(self.couplings):
            source, target = (second, first) if index % 2 == 0 else (first, second)
            coupling(source, target, conditioning[:, index], frame_lengths)
        return latent


class PriorChainGraph:
    """A PriorChain captured for up to rows sentences of frames frames; synthesizer.PriorGraph is its PyTorch counterpart."""

    @torch.no_grad()
    def __init__(
        self,
        chain: PriorChain,
        rows: int,
        frames: int,
        phones: int,
        stream: torch.cuda.Stream,
        pool: torch.cuda._POOL_HANDLE,
    ) -> None:
        self.chain = chain
        self.capacity = rows, frames, phones
        like = chain.content.phone_table
        with torch.cuda.stream(stream):
            self.codes = like.new_zeros((rows, frames // SEMANTIC_FRAME_STRIDE), dtype=torch.long)
            self.phones = like.new_zeros((rows, phones), dtype=torch.long)
            self.fusion_bias = like.new_zeros(rows, chain.channels)
            self.conditioning = like.new_zeros(rows, *chain.conditioning_shape)
            self.noise = like.new_zeros(rows, frames, chain.channels)
            self.lengths = like.new_zeros((2, rows), dtype=torch.int32)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                latent = chain(
                    self.codes, self.phones, self.fusion_bias, self.conditioning, self.noise, *self.lengths.unbind()
                )
                self.latent = latent.transpose(1, 2)

    def replay(
        self,
        batch: ContentBatch,
        timbre: torch.Tensor,
        flow_bias: torch.Tensor,
        noise: torch.Tensor,
        noise_scale: float,
    ) -> torch.Tensor:
        rows, _, frames = noise.shape
        self.codes[:rows, : batch.semantic_ids.shape[-1]].copy_(batch.semantic_ids[0])
        self.phones[:rows, : batch.phone_ids.shape[-1]].copy_(batch.phone_ids)
        self.fusion_bias[:rows].copy_(self.chain.content.fusion_bias(timbre[:, :, 0]))
        self.conditioning[:rows].copy_(flow_bias[..., 0])
        self.noise[:rows, :frames].copy_((noise * noise_scale).transpose(1, 2))
        # note (XXXXRT666): the kernels skip rows of length zero.
        unused = [0] * (self.capacity[0] - rows)
        lengths = torch.tensor(
            [batch.content_lengths + unused, batch.phone_lengths + unused], dtype=torch.int32, device="cpu"
        )
        self.lengths.copy_(lengths, non_blocking=True)
        self.graph.replay()
        return self.latent[:rows, :, :frames].clone()
