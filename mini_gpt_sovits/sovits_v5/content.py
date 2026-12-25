# SPDX-License-Identifier: Apache-2.0
"""The V5 flow conditioning as one chain of launches (sovits/conv.cu, sovits/attention.cu)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mini_gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE, V5_FEATURE_FRAME_STRIDE
from mini_gpt_sovits.sovits.conv import Convolution, Tile, weight_and_bias
from mini_gpt_sovits.sovits.prior import ContentChain, Reader, linear_map


if TYPE_CHECKING:
    from mini_gpt_sovits.sovits.synthesizer import ContentBatch
    from mini_gpt_sovits.sovits_v5.synthesizer import SoVITSV5Synthesizer


POINTWISE_TILE = Tile(1, 1, channel_tiles=16, ahead=8, ring=2)
GATE_TILE = Tile(1, 1, channel_tiles=16, ahead=8, ring=3)
BRIDGE_SLOPE = 0.01


class FeatureChain:
    """Semantic codes and phones to the conditioning features. The sum of the WaveNet's skip outputs is taken after its last projection, whose weights the skips carry."""

    @torch.no_grad()
    def __init__(self, model: SoVITSV5Synthesizer, *, frames: int, phones: int) -> None:
        encoder, waves = model.enc_p, model.wns1
        net = waves.enc
        self.channels = channels = net.hidden_channels
        self.content = ContentChain(encoder, model.quantizer.codebook, frames=frames, phones=phones)
        self.bridge = Reader(
            *weight_and_bias(model.bridge[0]),
            tile=POINTWISE_TILE,
            norm=encoder.encoder2.norm_layers_2[-1],
            activate=True,
        )
        # note (XXXXRT666): each content frame becomes two feature frames, which the first projection writes side by side.
        pre, pre_bias = weight_and_bias(waves.pre)
        repeats = V5_FEATURE_FRAME_STRIDE
        self.pre = Convolution(pre.repeat(repeats, 1, 1), pre_bias.repeat(repeats), tile=POINTWISE_TILE)
        self.gates = [
            Convolution(layer.weight, layer.bias, left=layer.padding[0], tile=GATE_TILE, finish="GATE")
            for layer in net.in_layers
        ]
        post, post_bias = linear_map(waves.proj)
        self.outputs = []
        for layer in net.res_skip_layers:
            weight, bias = linear_map(layer)
            residual, skip = weight[:-channels], weight[-channels:]
            residual_bias, skip_bias = bias[:-channels], bias[-channels:]
            weight, bias = torch.cat((residual, post @ skip)), torch.cat((residual_bias, post @ skip_bias))
            self.outputs.append(Convolution(weight.unsqueeze(-1), bias, tile=POINTWISE_TILE, residual=True))
        self.post_bias = post_bias.to(torch.float16)

    def __call__(
        self,
        codes: torch.Tensor,
        phones: torch.Tensor,
        fusion_bias: torch.Tensor,
        conditioning: torch.Tensor,
        frame_lengths: torch.Tensor,
        phone_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Codes [rows, frames / 2], phones [rows, phones] and conditioning [rows, layers * 2 * 512] to features [rows, 2 * frames, 512]."""
        states = self.content(codes, phones, fusion_bias, frame_lengths, phone_lengths)
        rows, frames, _ = states.value.shape
        channels, rate = self.channels, V5_FEATURE_FRAME_STRIDE
        new = states.value.new_empty
        bridged, doubled = new(rows, frames, channels), new(rows, frames, rate * channels)
        self.bridge(states, bridged, frame_lengths, slope_out=BRIDGE_SLOPE)
        # note (XXXXRT666): the residual state and the sum of the skips lie next to each other, so that one launch adds to both.
        both = new(rows, rate * frames, 2 * channels)
        hidden, features = both.split(channels, 2)
        self.pre([bridged], doubled, frame_lengths)
        hidden.copy_(doubled.view_as(hidden))
        features.copy_(self.post_bias)
        gated = new(rows, rate * frames, channels)
        for index, (gate, output) in enumerate(zip(self.gates, self.outputs, strict=True)):
            gate([hidden], gated, frame_lengths, rate=rate, extra=conditioning[:, index * 2 * channels :])
            target = both if index + 1 < len(self.gates) else features
            output([gated], target, frame_lengths, rate=rate, residual=target)
        return features


class FeatureChainGraph:
    """A FeatureChain captured for up to rows sentences; synthesizer.ContentFeatureGraph is its PyTorch counterpart."""

    @torch.no_grad()
    def __init__(
        self,
        chain: FeatureChain,
        rows: int,
        frames: int,
        phones: int,
        stream: torch.cuda.Stream,
        pool: torch.cuda._POOL_HANDLE,
    ) -> None:
        self.chain = chain
        like = chain.content.phone_table
        with torch.cuda.stream(stream):
            self.semantic_ids = like.new_zeros((1, rows, frames // SEMANTIC_FRAME_STRIDE), dtype=torch.long)
            self.phone_ids = like.new_zeros((rows, phones), dtype=torch.long)
            self.fusion_bias = like.new_zeros(rows, chain.content.channels)
            self.conditioning = like.new_zeros(rows, len(chain.gates) * 2 * chain.channels)
            self.lengths = like.new_zeros((2, rows), dtype=torch.int32)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                features = chain(
                    self.semantic_ids[0],
                    self.phone_ids,
                    self.fusion_bias,
                    self.conditioning,
                    *self.lengths.unbind(),
                )
                self.features = features.transpose(1, 2)

    def replay(self, batch: ContentBatch, timbre_embedding: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        rows, phones = batch.phone_ids.shape
        codes = batch.semantic_ids.shape[-1]
        self.semantic_ids[:, :rows, :codes].copy_(batch.semantic_ids)
        self.phone_ids[:rows, :phones].copy_(batch.phone_ids)
        self.fusion_bias[:rows].copy_(self.chain.content.fusion_bias(timbre_embedding[:, :, 0]))
        self.conditioning[:rows].copy_(conditioning[..., 0])
        # note (XXXXRT666): the kernels skip rows of length zero.
        unused = [0] * (self.lengths.shape[1] - rows)
        lengths = torch.tensor(
            [batch.content_lengths + unused, batch.phone_lengths + unused], dtype=torch.int32, device="cpu"
        )
        self.lengths.copy_(lengths, non_blocking=True)
        self.graph.replay()
        return self.features[:rows, :, : codes * SEMANTIC_FRAME_STRIDE * V5_FEATURE_FRAME_STRIDE].clone()
