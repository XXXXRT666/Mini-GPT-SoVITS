# SPDX-License-Identifier: Apache-2.0
"""What the V5 sampler prepares for its kernels; running them needs a GPU."""

import pytest
import torch

from mini_gpt_sovits.cuda_kernels.launcher import pack_fragments
from mini_gpt_sovits.sovits_v5.dit import TEXT_CHANNELS
from mini_gpt_sovits.sovits_v5.dit_embeddings import TextEmbedding
from mini_gpt_sovits.sovits_v5.sampler import (
    ANY,
    ATTENTION_OUT,
    ENTER,
    EXPAND,
    LEAVE,
    QUERY_KEY_VALUE,
    QUERY_KEY_VALUE_FP8,
    REDUCE,
    TILE,
    Shape,
    by_unit,
    embed_text,
    tiled,
)


SHAPES = ATTENTION_OUT, ENTER, EXPAND, LEAVE, QUERY_KEY_VALUE, QUERY_KEY_VALUE_FP8, REDUCE


@pytest.fixture
def embedding() -> TextEmbedding:
    torch.manual_seed(0)
    module = TextEmbedding(TEXT_CHANNELS, 2, 2)
    for parameter in module.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    return module.eval().requires_grad_(False)


def test_tiled_keeps_strips_of_eight_channels_together() -> None:
    states = torch.arange(2 * 70 * 16, dtype=torch.float32).view(2, 70, 16)
    tiles = tiled(states, 3)
    assert tiles.shape == (2, 3, 2, TILE, 8)
    torch.testing.assert_close(tiles[1, 1, 1, 5], states[1, TILE + 5, 8:])
    assert not tiles[:, 1, :, 70 - TILE :].any() and not tiles[:, 2].any()


def test_embed_text_matches_the_module(embedding: TextEmbedding) -> None:
    conditioning = torch.randn(2, 60, TEXT_CHANNELS)
    actual, _ = embed_text(embedding, conditioning, None, torch.zeros(2, dtype=torch.long), None)
    torch.testing.assert_close(actual, embedding(conditioning, None), atol=1e-4, rtol=1e-4)


def test_embed_text_ignores_the_padding_of_a_shorter_row(embedding: TextEmbedding) -> None:
    conditioning, lengths = torch.randn(2, 60, TEXT_CHANNELS), torch.tensor([60, 41])
    mask = (torch.arange(60) < lengths[:, None])[..., None]
    together, _ = embed_text(embedding, conditioning, mask, torch.zeros(2, dtype=torch.long), None)
    alone, _ = embed_text(embedding, conditioning[1:, :41], None, torch.zeros(1, dtype=torch.long), None)
    torch.testing.assert_close(together[1, :41], alone[0], atol=1e-4, rtol=1e-4)


def test_embed_text_goes_on_from_a_context(embedding: TextEmbedding) -> None:
    """The first block of the later frames sees the same convolution inputs and norms as in one pass over all frames."""
    embedding.text_blocks = embedding.text_blocks[:1]
    conditioning = torch.randn(1, 80, TEXT_CHANNELS)
    whole, kept = embed_text(embedding, conditioning, None, torch.zeros(1, dtype=torch.long), None, (50,))
    later, _ = embed_text(embedding, conditioning[:, 50:], None, torch.tensor([50]), kept[50])
    torch.testing.assert_close(later, whole[:, 50:], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: f"{shape.inputs}-{shape.outputs}")
def test_layouts_divide_the_outputs(shape: Shape) -> None:
    for layouts in (shape.wgmma_layouts, shape.warp_layouts):
        limits = [limit for limit, _ in layouts]
        assert limits == sorted(limits) and limits[-1:] in ([ANY], [])
        assert all(shape.outputs % layout.outputs == 0 for _, layout in layouts)
        assert all(layout.outputs % layout.sum_channels == 0 for _, layout in layouts)


def test_by_unit_puts_the_units_of_a_block_in_order() -> None:
    fragments = pack_fragments(torch.randn(64, 48))
    units = by_unit(fragments, 32)
    assert units.shape == (2, 3, 2, 32, 8)
    torch.testing.assert_close(units[1, 2, 0], fragments[2, 2])
