# SPDX-License-Identifier: Apache-2.0
"""Exercise the PyTorch-only CUDA graphs on batches with padding and reused slots."""

from unittest.mock import Mock

import pytest
import torch

from mini_gpt_sovits import platform
from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.sovits.decoder import Generator
from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.t2s.runner import TextToSemanticRunner


pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="requires NVIDIA CUDA")


@pytest.fixture(autouse=True)
def pytorch_only(monkeypatch):
    monkeypatch.setattr(current_platform, "has_triton", lambda: False)


@pytest.mark.parametrize("disable_varlen", [False, True])
@torch.no_grad()
def test_pytorch_graphs_reuse_slots_and_preserve_inactive_rows(monkeypatch, disable_varlen):
    monkeypatch.setattr(platform, "DISABLE_VARLEN", disable_varlen)
    cfg = GPTSoVITSConfig(
        hidden_size=64, num_attention_heads=2, head_dim=32, intermediate_size=128, num_hidden_layers=2
    )
    model = GPTSoVITSTextToSemanticModel(cfg).half().cuda().eval()
    pool = KVPool(
        layers=2,
        heads=2,
        head_dim=32,
        slots=64,
        rows=4,
        context_length=600,
        dtype=torch.float16,
        device=torch.device("cuda"),
    )
    runner = TextToSemanticRunner(model, pool, cuda_graphs=True)
    assert set(runner.plain_graphs) == {512, 600}
    if disable_varlen:
        assert not current_platform.supports_torch_varlen(pool.device)
        assert not current_platform.supports_paged_fa3(pool.device)
    graph = runner.prefill_graphs[2, 320]
    a = torch.randn(7, 64, device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    graph.replay([a, b], [3, 2], [7, 7], torch.arange(1, 15, device="cuda"))
    saved = pool.keys[0][4:15].clone()
    slots = torch.arange(1, 4, device="cuda")
    result = graph.replay([b[:3]], [2], [3], slots)
    torch.testing.assert_close(saved, pool.keys[0][4:15], atol=0, rtol=0)
    expected = model.prefill(b[:3], [2], [3], pool, slots)
    torch.testing.assert_close(result, expected, atol=0.005, rtol=0.005)

    # Three live rows replay a four-row graph. Row 1 stays inactive on both sides of the length boundary.
    rows = torch.tensor([3, 0, 2], device="cuda")
    pool.req_to_token[:4].fill_(2)
    runner.last_tokens[1] = 42
    for step in (511, 512):
        lengths = torch.tensor([step, 4, 8], device="cuda")
        tokens = runner.last_tokens[rows]
        runner.decode_step(rows, lengths, slots, step + 1, [Mock() for _ in range(3)])
        torch.testing.assert_close(pool.req_to_token[rows, lengths], slots.int())
        expected = model(tokens, lengths + 1, rows, slots, pool, step + 1)
        torch.testing.assert_close(runner.graph_logits[:3], expected, atol=0.005, rtol=0.005)
    assert runner.generated_counts[:4].tolist() == [2, 0, 2, 2]
    assert runner.last_tokens[1] == 42
    assert (pool.req_to_token[1] == 2).all()


@torch.no_grad()
def test_pytorch_waveform_graph_masks_single_row_padding():
    decoder = (
        Generator(
            initial_channels=8,
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
            upsample_rates=[2],
            upsample_initial_channel=32,
            upsample_kernel_sizes=[4],
            timbre_channels=0,
            has_output_bias=False,
        )
        .half()
        .cuda()
        .eval()
    )
    latent = torch.randn(1, 8, 39, device="cuda", dtype=torch.float16)
    expected = decoder(latent, None)
    decoder.use_channels_last()
    decoder.capture_waveforms((64,), max_batch_size=1)
    assert not decoder.fuse_activations
    torch.testing.assert_close(decoder(latent, None), expected, atol=0.002, rtol=0.002)
