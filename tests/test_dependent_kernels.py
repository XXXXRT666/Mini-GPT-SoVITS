# SPDX-License-Identifier: Apache-2.0
"""The compiled kernels and the weight layouts they read; running them needs a GPU."""

import io
import itertools
import struct
import tarfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mini_gpt_sovits import nn
from mini_gpt_sovits.cuda_kernels import compiler, launcher
from mini_gpt_sovits.cuda_kernels.compiler import compile_job, compile_jobs, find_nvrtc, listed_variants
from mini_gpt_sovits.cuda_kernels.launcher import (
    KERNELS,
    TARGETS,
    Kernel,
    Target,
    kernel_target,
    pack_fp8_fragments,
    pack_fragments,
    supports_cuda_kernels,
)
from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.sovits.conv import WarpTile, pack_tiles, pack_weight, upsampling_weight, warp_window
from mini_gpt_sovits.sovits_v5 import dit, sampler
from mini_gpt_sovits.t2s.decode_layers import (
    MAX_DECODE_LAYER_ROWS,
    Layout,
    kernel_defines,
    layout,
    supports_decode_layers,
)
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel


@pytest.mark.parametrize(("stride", "size"), [(10, 16), (8, 16), (2, 2), (2, 8)])
def test_upsampling_as_an_ordinary_convolution(stride: int, size: int) -> None:
    layer = nn.ConvTranspose1d(4, 3, size, stride, padding=(size - stride) // 2)
    torch.nn.init.normal_(layer.weight)
    assert layer.bias is not None
    torch.nn.init.normal_(layer.bias)
    hidden = torch.randn(2, 4, 9)
    weight, left = upsampling_weight(layer)
    padded = F.pad(hidden, (left, weight.shape[2] - 1 - left))
    frames = F.conv1d(padded, weight, layer.bias.repeat(stride))
    actual = frames.unflatten(1, (stride, 3)).permute(0, 2, 3, 1).flatten(2)
    torch.testing.assert_close(actual, layer(hidden), atol=1e-5, rtol=1e-5)


def test_pack_weight_orders_strips_and_pads_units() -> None:
    weight = torch.arange(16 * 24 * 3, dtype=torch.float32).view(16, 24, 3)
    packed = pack_weight(weight, channels=16, ahead=4)
    # note (XXXXRT666): 3 taps of one strip pair, then the odd strips of taps 0 and 1, then of tap 2 alone, padded to 8 units
    assert packed.shape == (1, 8, 2, 16, 8)
    torch.testing.assert_close(packed[0, 1, 1].float(), weight[:, 8:16, 1])
    torch.testing.assert_close(packed[0, 3, 1].float(), weight[:, 16:24, 1])
    torch.testing.assert_close(packed[0, 4, 0].float(), weight[:, 16:24, 2])
    assert not packed[0, 4, 1].any() and not packed[0, 5:].any()


def test_pack_fragments_gives_each_lane_its_part_of_a_tile() -> None:
    weight = torch.arange(17 * 32, dtype=torch.float32).view(17, 32)
    packed = pack_fragments(weight)
    assert packed.shape == (2, 2, 32, 8)
    # note (XXXXRT666): lane 6 is group 1, quad 2 of the m16n8k16 A fragment: rows 1 and 9, columns 4, 5, 12 and 13
    rows, columns = [1, 1, 9, 9, 1, 1, 9, 9], [4, 5, 4, 5, 12, 13, 12, 13]
    torch.testing.assert_close(packed[0, 1, 6], weight[rows, [16 + column for column in columns]])
    assert not packed[1, 0, 4:].any()


def test_pack_fp8_fragments_alternates_two_units() -> None:
    weight = (torch.arange(32 * 64) % 251).to(torch.uint8).view(32, 64)
    packed = pack_fp8_fragments(weight)
    assert packed.shape == (2, 2, 32, 16)
    # note (XXXXRT666): lane 6 of tile 1 has outputs 17 and 25, inputs 4 and 5 of both strips, of the third and the fourth 16 inputs.
    rows, inputs = (17, 25, 17, 25), (36, 36, 44, 44)
    expected = [
        weight[row, first + unit + byte] for row, first in zip(rows, inputs) for unit in (0, 16) for byte in (0, 1)
    ]
    torch.testing.assert_close(packed[1, 1, 6], torch.stack(expected))


def test_pack_tiles_holds_the_units_of_pack_weight() -> None:
    weight = torch.arange(32 * 24 * 3, dtype=torch.float32).view(32, 24, 3)
    units, tiles = (pack(weight, channels=32, ahead=4) for pack in (pack_weight, pack_tiles))
    assert tiles.shape == (1, 8, 2, 32, 8)
    # note (XXXXRT666): lane 6 of tile 1 has outputs 17 and 25, inputs 4 and 5 of both strips.
    expected = [units[0, 1, strip, output, column] for strip in (0, 1) for output in (17, 25) for column in (4, 5)]
    torch.testing.assert_close(tiles[0, 1, 1, 6], torch.stack(expected))


@pytest.mark.parametrize("target", TARGETS.values(), ids=lambda target: target.architecture)
def test_decode_layouts_follow_the_number_of_processors(target: Target) -> None:
    """No block has more rows than the batch needs, and every kernel they take is listed."""
    alike = target.architecture, "decode.cu"
    listed = {variant.defines for variant in listed_variants() if (variant.target, variant.file) == alike}
    for processors, rows in itertools.product(range(1, 257), range(1, MAX_DECODE_LAYER_ROWS + 1)):
        cut = layout(rows, target, processors)
        assert (
            8 % cut.head_rows == 0 and cut.window % 64 == 0 and (not cut.window or target.dependent and cut.heads == 1)
        )
        assert cut.head_rows < 2 * rows and cut.groups <= -(-rows // 8)
        assert kernel_defines(rows, cut) in listed


def test_decode_layouts_are_the_measured_ones() -> None:
    rows = (1, 2, 4, 5, 8, 16, 32, 64, 128)
    h200 = [(1, 512, 1, 64)] * 3 + [(2, 512, 1, 64)] * 3 + [(4, 320, 1, 64), (4, 0, 2, 64, 2), (8, 0, 2, 64, 2)]
    rtx_4090 = [(1, 0, 1, 32)] * 3 + [(2, 0, 1, 32)] * 2 + [(4, 0, 1, 64), (4, 0, 1, 64, 2)] + [(8, 0, 2, 64, 2)] * 2
    rtx_5090 = [(1, 512, 1, 64)] * 4 + [(2, 256, 1, 64)] * 2 + [(4, 128, 2, 64)] + [(4, 0, 2, 64)] * 2
    rtx_5060_ti = [(1, 512, 1, 64)] * 2 + [(2, 256, 1, 64), (4, 128, 1, 64), (4, 128, 1, 64)]
    rtx_5060_ti += [(4, 0, 2, 64)] + [(8, 0, 2, 64, 2)] * 3
    rtx_4060_ti = [(1, 0, 1, 64), (2, 0, 1, 64)] + [(4, 0, 1, 64)] + [(4, 0, 1, 64, 2)] * 2
    rtx_4060_ti += [(4, 0, 2, 64, 2)] + [(8, 0, 2, 64, 2)] * 3
    ada, blackwell = (8, 9), (12, 0)
    cards = (((9, 0), 132, h200), (ada, 128, rtx_4090), (ada, 34, rtx_4060_ti))
    cards += ((blackwell, 170, rtx_5090), (blackwell, 36, rtx_5060_ti))
    for capability, processors, expected in cards:
        assert [layout(count, TARGETS[capability], processors) for count in rows] == [Layout(*cut) for cut in expected]


def test_flow_layouts_scale_with_the_number_of_processors() -> None:
    cuts = ((11, "one"), (sampler.ANY, "two"))
    assert [sampler.pick(cuts, tiles, 132) for tiles in (1, 11, 12, 176)] == ["one", "one", "two", "two"]
    assert [sampler.pick(cuts, tiles, 24) for tiles in (1, 2, 3)] == ["one", "one", "two"]


@pytest.mark.parametrize("initial", [512, 768])
@pytest.mark.parametrize(
    "target", [target for target in TARGETS.values() if not target.wgmma], ids=lambda target: target.architecture
)
def test_tiles_without_wgmma_cover_the_generator(initial: int, target: Target) -> None:
    """All channels of a residual block, whole numbers of output tiles, and less than 100 KB for the input."""
    widest_halo = (11 - 1) * 5
    for channels in (initial >> step for step in range(1, 6)):
        tile = WarpTile.for_shape(channels, channels, target) if channels >= 256 else warp_window(channels, target)[0]
        assert channels >= 256 or 0 <= tile.channels - channels < 16
        assert -(-channels // 16) * 16 % tile.channels == 0
        assert (tile.frames + widest_halo) * channels * 2 < 99 * 1024


def test_listed_kernels_have_a_source_and_a_target() -> None:
    variants = listed_variants()
    assert variants == sorted(set(variants))
    assert {variant.target for variant in variants} == {target.architecture for target in TARGETS.values()}
    with_kernels = (path for path in KERNELS.glob("*.cu") if "\nSHARED(" in path.read_text("utf-8"))
    assert {variant.file for variant in variants} == {path.name for path in with_kernels}


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        ([(8, 6), (8, 9)], {"sm_80", "sm_89"}),
        ([(10, 3), (12, 0)], {"sm_100", "sm_120"}),
        ([(7, 5)], set()),
        ([], {target.architecture for target in TARGETS.values()}),
    ],
)
def test_kernels_are_provided_for_the_gpus_of_the_machine(
    monkeypatch: pytest.MonkeyPatch, capabilities: list[tuple[int, int]], expected: set[str]
) -> None:
    compiled: list[compiler.Variant] = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: capabilities[index])
    monkeypatch.setattr(compiler, "provide", compiled.extend)
    compiler.provide_for_machine()
    assert {variant.target for variant in compiled} == expected


def test_downloading_leaves_what_the_release_lacks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(launcher, "CUBINS", tmp_path)
    monkeypatch.setattr(compiler, "CUBINS", tmp_path)
    released, lacking = listed_variants()[:2]
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:xz") as bundle:
        for name in (released.path.name, "NOTICE", "../outside.cubin"):
            member = tarfile.TarInfo(name)
            member.size = 5
            bundle.addfile(member, io.BytesIO(b"cubin"))
    monkeypatch.setattr(compiler, "fetch_release", archive.getvalue)
    assert compiler.download_missing([released, lacking]) == [lacking]
    assert released.path.read_bytes() == b"cubin"
    assert [path.name for path in tmp_path.iterdir()] == [released.path.name]
    monkeypatch.setattr(compiler, "fetch_release", lambda: b"")
    assert compiler.download_missing([released, lacking]) == [lacking]


def test_every_kernel_file_compiles(tmp_path: Path) -> None:
    """One variant of each file for each target; running them needs a GPU."""
    try:
        find_nvrtc()
    except FileNotFoundError:
        pytest.skip("PyTorch has no NVRTC here")
    first = {(variant.target, variant.file): variant for variant in listed_variants()}
    paths = [tmp_path / f"{index}.cubin" for index in range(len(first))]
    compile_jobs([compile_job(variant, path) for variant, path in zip(first.values(), paths, strict=True)])
    assert all(path.stat().st_size for path in paths)


@pytest.mark.parametrize("fp8", [False, True])
def test_queries_keys_and_values_match_pytorch(fp8: bool) -> None:
    if not torch.cuda.is_available() or not supports_cuda_kernels(torch.device("cuda")):
        pytest.skip("this GPU does not run the kernels")
    elif fp8 and not kernel_target().fp8:
        pytest.skip("this GPU does not multiply FP8")
    else:
        torch.manual_seed(0)
    attention = dit.SelfAttention(1024).cuda().half()
    attention.fuse_projections(fp8=fp8)
    assert attention.fused_projection is not None
    weight, bias = attention.fused_projection
    hidden = torch.randn(1, 64, 1024, device="cuda").half()
    normalized = F.layer_norm(hidden.float(), (1024,), eps=dit.LAYER_NORM_EPSILON)
    expected = F.linear(normalized, weight.float(), bias.float())
    phases = dit.compute_rotary_phases(128, hidden.device)
    dit.apply_rotary(expected, phases[:64])

    if fp8:
        product = sampler.quantized_projection(attention)
    else:
        product = sampler.Product(sampler.QUERY_KEY_VALUE, weight, bias)
    # note (XXXXRT666): a row of two tiles, of which the first one is empty.
    tiles = F.pad(sampler.tiled(hidden, 1), (0, 0, 0, 0, 0, 0, 1, 0)).contiguous()
    parts = tiles.float().view(2, 8, -1, 64, 8)
    sums = torch.stack((parts.sum((2, 4)), parts.square().sum((2, 4))), -1)
    row = torch.frombuffer(bytearray(struct.pack("<iiiiQ", 64, 0, 0, 0, 0)), dtype=torch.uint8).cuda()
    unused = torch.zeros(1, device="cuda")
    scale, shift = torch.ones(1024, device="cuda").half(), torch.zeros(1024, device="cuda").half()
    actual = torch.empty(1, 2, 384, 64, 8, device="cuda").half()
    shape_layout = product.shape.layout(1)
    sampler.product_kernel(product.shape, shape_layout)(
        (1, 3072 // shape_layout.outputs),
        tiles,
        product.weights[shape_layout.outputs],
        product.bias,
        actual,
        unused,
        unused,
        sums,
        8,
        scale,
        shift,
        unused,
        torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
        row,
        torch.view_as_real(phases).contiguous(),
        2,
        product.scale,
    )
    error = actual[:, 1].transpose(1, 2).flatten(2).float() - expected
    assert error.norm() / expected.norm() < (0.1 if fp8 else 0.01)


@pytest.mark.parametrize("stride", [4, 5, 48, 64, 128, 200])
def test_the_block_cache_samples_every_stride_th_frame_of_a_row(stride: int) -> None:
    """Each row changes in another frame. Only the rows where that frame is sampled run again, and they keep new residuals of the sampled frames."""
    if not torch.cuda.is_available() or not supports_cuda_kernels(torch.device("cuda")):
        pytest.skip("this GPU does not run the kernels")
    else:
        frames, row_tiles = 2 * sampler.TILE + 30, 4
    capacity, width = frames * (row_tiles - 1), sampler.HIDDEN_CHANNELS

    def states(values: torch.Tensor) -> torch.Tensor:
        tiles = sampler.tiled(values.half().cuda().expand(frames, frames, width), row_tiles - 1)
        return F.pad(tiles, (0, 0, 0, 0, 0, 0, 1, 0)).flatten(0, 1).contiguous()

    entered, front_added, added, hidden, later = (states(torch.full((1, 1, 1), value)) for value in (0.0, 1, 0, 9, 3))
    front = states(1 + 4 * torch.eye(frames)[..., None])
    rows = torch.zeros(frames, sampler.ROW_FIELDS, dtype=torch.int32, device="cuda")
    rows[:, 0] = frames
    listed = torch.arange(frames * row_tiles, device="cuda").view(frames, -1)[:, 1:]
    tiles = torch.cat((torch.tensor([capacity], device="cuda"), listed.flatten())).int()
    work, change = torch.zeros_like(tiles), torch.zeros(frames * row_tiles, 2, device="cuda")
    sums = torch.zeros(frames * row_tiles, sampler.CACHE_SLICES, sampler.TILE, 2, device="cuda")
    compare, choose, settle = (Kernel(sampler.SOURCE, name, "CACHE=1") for name in ("compare", "choose", "settle"))
    shared = tiles, rows, row_tiles, stride
    compare((capacity,), entered, front, front_added, change, *shared)
    choose((1,), change, rows, work, frames, row_tiles, 0, 0.05)
    sampled = torch.arange(frames, device="cuda") % stride == 0
    assert torch.equal(rows[:, 3] == 0, sampled)
    assert torch.equal(work[1 : 1 + work[0]], listed[sampled].flatten().int())
    settle((capacity, sampler.CACHE_SLICES), entered, later, hidden, added, front_added, sums, *shared)
    kept = front_added.view(frames, row_tiles, -1, sampler.TILE, 8)[:, 1:]
    kept = kept.transpose(2, 3).reshape(frames, -1, width)[:, :frames]
    expected = torch.where(sampled[:, None] & sampled, 3.0, 1.0)
    assert torch.equal(kept.float(), expected[..., None].expand_as(kept))


@pytest.mark.parametrize(("width", "expected"), [(1024, True), (768, False)])
def test_the_row_kernels_need_the_bert_width_of_the_released_models(width: int, expected: bool) -> None:
    config = GPTSoVITSConfig(num_hidden_layers=1, bert_feature_size=width)
    assert supports_decode_layers(GPTSoVITSTextToSemanticModel(config).half()) is expected
