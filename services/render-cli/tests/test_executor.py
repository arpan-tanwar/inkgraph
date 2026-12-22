import math
from typing import Any

import moderngl
import numpy as np
import pytest

from helpers import (
    BLUE,
    RED,
    WHITE,
    fixture_json,
    fixture_plan,
    make_pass,
    make_plan,
    passthrough_plan,
    photo_image,
    quadrant_image,
    solid_image,
)
from inkgraph_cli.errors import RenderError
from inkgraph_cli.executor import BitDepth, Frame, HeadlessRenderer, Image, pack_uniform
from inkgraph_cli.metrics import compare_images
from inkgraph_cli.plan import ExecutionPlan, estimate_vram_bytes, parse_plan
from inkgraph_cli.shaders import KERNELS, UniformMeta

PLANS = ["two-color-riso", "riso-dot-gain-1", "riso-dot-gain-2", "riso-dot-gain-3"]


def _resources(plan: ExecutionPlan, image: Image) -> dict[str, Image]:
    return dict.fromkeys(plan.image_uris, image)


def _assert_identical(expected: Frame, actual: Frame) -> None:
    result = compare_images(expected, actual)
    assert (result.psnr, result.differing_pixels) == (math.inf, 0)


# ---------------------------------------------------------------------------
# Uniform packing (no GPU)
# ---------------------------------------------------------------------------


def test_uniform_packing() -> None:
    palette = UniformMeta("u_palette", "vec4", 8)
    packed = np.frombuffer(pack_uniform(palette, (RED, BLUE)), np.float32).reshape(8, 4)
    np.testing.assert_array_equal(packed[:2], np.array([RED, BLUE], np.float32))
    assert not packed[2:].any()
    assert pack_uniform(UniformMeta("n", "int"), 3) == np.int32(3).tobytes()
    assert pack_uniform(UniformMeta("x", "float"), 3) == np.float32(3).tobytes()
    assert (
        pack_uniform(UniformMeta("v", "vec2"), (1, 2.5)) == np.array([1, 2.5], np.float32).tobytes()
    )


@pytest.mark.parametrize(
    ("meta", "value"),
    [
        (UniformMeta("u", "int"), 1.5),
        (UniformMeta("u", "int"), 2**40),
        (UniformMeta("u", "float"), (1.0,)),
        (UniformMeta("u", "float"), 1e300),
        (UniformMeta("u", "vec2"), (1.0, 2.0, 3.0)),
        (UniformMeta("u", "vec4"), 1.0),
        (UniformMeta("u", "vec4", 8), (RED,) * 9),
        (UniformMeta("u", "vec4", 8), ((1.0, 2.0),)),
    ],
)
def test_uniform_packing_rejects(meta: UniformMeta, value: Any) -> None:  # noqa: ANN401
    with pytest.raises(RenderError, match="uniform u"):
        pack_uniform(meta, value)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel_id", KERNELS)
def test_every_kernel_compiles(renderer: HeadlessRenderer, kernel_id: str) -> None:
    renderer.compile_kernel(kernel_id)


@pytest.mark.parametrize("bit_depth", [8, 16])
@pytest.mark.parametrize("name", PLANS)
def test_tiled_equals_full_frame(
    renderer: HeadlessRenderer, name: str, bit_depth: BitDepth
) -> None:
    plan = fixture_plan(f"{name}.inkplan.json")
    resources = _resources(plan, photo_image(417, 333))
    full = renderer.render_full_frame(plan, resources, bit_depth=bit_depth)
    assert full.shape == (plan.canvas.height, plan.canvas.width, 4)
    assert full.dtype == (np.uint8 if bit_depth == 8 else np.uint16)
    assert full[..., :3].std() > 0.05 * np.iinfo(full.dtype).max  # not blank
    _assert_identical(full, renderer.render_tiled(plan, resources, bit_depth=bit_depth))


@pytest.mark.parametrize("tile_size", [37, 64, 700, 1024])
def test_any_tile_size_is_invisible(renderer: HeadlessRenderer, tile_size: int) -> None:
    plan = fixture_plan("riso-dot-gain-3.inkplan.json")
    resources = _resources(plan, photo_image(417, 333))
    full = renderer.render_full_frame(plan, resources)
    _assert_identical(full, renderer.render_tiled(plan, resources, tile_size=tile_size))


def test_full_frame_barriers_are_cropped_per_tile(renderer: HeadlessRenderer) -> None:
    """Mark the blue screen and everything upstream of it as full-frame, as graph-core would."""
    data = fixture_json("riso-dot-gain-3.inkplan.json")
    for p in data["passes"]:
        if p["node"] in ("src", "sep_blue", "screen_blue"):
            p.update(margin=None, fullFrame=True)
        if p["node"] == "screen_blue":
            p["radius"] = None
    plan = parse_plan(data)
    resources = _resources(plan, photo_image(417, 333))
    full = renderer.render_full_frame(plan, resources)
    _assert_identical(full, renderer.render_tiled(plan, resources, tile_size=128))

    fresh = parse_plan(data)  # a new plan object drops the pooled textures
    renderer.render_tiled(fresh, resources, tile_size=128)
    assert renderer.allocated_bytes == estimate_vram_bytes(fresh, 128)


def test_non_builtin_kernels_tile_seamlessly(renderer: HeadlessRenderer) -> None:
    src = make_pass("src", "image_source@1")
    grain = {"u_amount": 0.5, "u_scale": 1.5, "u_seed": 7}
    duotone = {"u_shadowColor": BLUE, "u_highlightColor": WHITE, "u_contrast": 1.1}
    ink = {"u_palette": [RED], "u_paletteCount": 1, "u_inkIndex": 0}
    dither = {"u_levels": 2, "u_matrixSize": 8, "u_spread": 1}
    color = make_plan(
        300,
        200,
        src,
        make_pass("tone", "oklab_duotone@1", {"image": "src"}, duotone),
        make_pass("grain", "paper_grain_blend@1", {"in": "tone"}, grain),
        make_pass("out", "output@1", {"in": "grain"}),
    )
    gray = make_plan(
        300,
        200,
        src,
        make_pass("sep", "spot_separation@1", {"image": "src"}, ink),
        make_pass("dither", "ordered_dither@1", {"in": "sep"}, dither),
        make_pass("gray", "mask_to_gray@1", {"in": "dither"}),
        make_pass("out", "output@1", {"in": "gray"}),
    )
    for plan in (color, gray):
        resources = _resources(plan, photo_image(300, 200))
        full = renderer.render_full_frame(plan, resources)
        assert full[..., :3].std() > 5
        _assert_identical(full, renderer.render_tiled(plan, resources, tile_size=64))


@pytest.mark.parametrize("tiled", [False, True])
def test_output_is_upright(renderer: HeadlessRenderer, tiled: bool) -> None:
    plan = passthrough_plan(100, 60)
    image = quadrant_image(100, 60)
    render = renderer.render_tiled if tiled else renderer.render_full_frame
    upright = render(plan, {"in.png": image})
    # At 1:1 the sRGB -> linear RGBA16F -> sRGB round trip is lossless here.
    np.testing.assert_array_equal(upright, image)
    raw = render(plan, {"in.png": image}, flip_output=False)
    np.testing.assert_array_equal(raw, image[::-1])


def test_all_srgb_codes_and_straight_alpha_survive(renderer: HeadlessRenderer) -> None:
    ramp = np.empty((2, 256, 4), np.uint8)
    ramp[0] = np.arange(256)[:, None]
    ramp[0, :, 3] = 255
    ramp[1] = (200, 100, 50, 128)
    out = renderer.render_full_frame(passthrough_plan(256, 2), {"in.png": ramp})
    np.testing.assert_array_equal(out[0], ramp[0])
    assert np.abs(out[1].astype(int) - ramp[1]).max() <= 1  # premultiplied in half floats


def test_source_edges_clamp(renderer: HeadlessRenderer) -> None:
    """A 2x1 image stretched to 16 px: repeat wrapping would blend the opposite edge in."""
    image = np.array([[[255, 0, 0, 255], [0, 0, 255, 255]]], np.uint8)
    out = renderer.render_full_frame(passthrough_plan(16, 1), {"in.png": image})
    assert out[0, 0].tolist() == [255, 0, 0, 255]
    assert out[0, -1].tolist() == [0, 0, 255, 255]


def test_spot_red_is_exact(renderer: HeadlessRenderer) -> None:
    """A solid #FF3B1D original, separated and printed on white, comes back as #FF3B1D."""
    ink = {"u_palette": [RED, BLUE], "u_paletteCount": 2, "u_inkIndex": 0}
    plan = make_plan(
        96,
        64,
        make_pass("paper", "paper_stock@1", uniforms={"u_tone": WHITE, "u_grain": 0}),
        make_pass("src", "image_source@1"),
        make_pass(
            "sep",
            "spot_separation@1",
            {"image": "src"},
            {"u_palette": [RED], "u_paletteCount": 1, "u_inkIndex": 0},
        ),
        make_pass("ink", "ink_layer@1", {"base": "paper", "coverage": "sep"}, ink),
        make_pass("out", "output@1", {"in": "ink"}),
    )
    out = renderer.render_full_frame(plan, {"in.png": solid_image(96, 64, (0xFF, 0x3B, 0x1D))})
    assert np.unique(out.reshape(-1, 4), axis=0).tolist() == [[0xFF, 0x3B, 0x1D, 0xFF]]


def test_dot_gain_matches_a_cpu_reference(renderer: HeadlessRenderer) -> None:
    """The ping-pong schedule runs exactly `u_iterations` steps, each reading the previous one."""
    ink = {"u_palette": [(0.0, 0.0, 0.0, 1.0)], "u_paletteCount": 1, "u_inkIndex": 0}
    image = solid_image(33, 21, (255, 255, 255))
    image[8:12, 10:20, :3] = 0

    def render(iterations: int) -> Frame:
        passes = [
            make_pass("src", "image_source@1", margin=iterations),
            make_pass("sep", "spot_separation@1", {"image": "src"}, ink, margin=iterations),
            make_pass("gray", "mask_to_gray@1", {"in": "gain" if iterations else "sep"}),
            make_pass("out", "output@1", {"in": "gray"}),
        ]
        if iterations:
            uniforms = {"u_amount": 0.6, "u_iterations": iterations}
            gain = make_pass("gain", "dot_gain@1", {"in": "sep"}, uniforms, radius=iterations)
            passes.insert(2, gain)
        return renderer.render_full_frame(make_plan(33, 21, *passes), {"in.png": image})

    def coverage(frame: Frame) -> np.ndarray[Any, np.dtype[np.float64]]:
        encoded = frame[..., 0] / 255
        linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
        return np.asarray(1 - linear)

    kernel = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]]) / 12
    for iterations in (1, 2, 3, 4):
        expected = coverage(render(0))
        strength = 1 - (1 - 0.6) ** (1 / iterations)
        for _ in range(iterations):
            padded = np.pad(expected, 1, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
            neighbors = (windows * kernel).sum(axis=(2, 3))
            expected = expected + strength * neighbors * (1 - expected)
        np.testing.assert_allclose(coverage(render(iterations)), expected, atol=0.012)


# ---------------------------------------------------------------------------
# Resources and lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PLANS)
@pytest.mark.parametrize("tile_size", [None, 256])
def test_vram_estimate_equals_real_allocation(
    renderer: HeadlessRenderer, name: str, tile_size: int | None
) -> None:
    plan = fixture_plan(f"{name}.inkplan.json")  # a new plan object drops the pooled textures
    resources = _resources(plan, photo_image(64, 64))
    if tile_size is None:
        renderer.render_full_frame(plan, resources)
    else:
        renderer.render_tiled(plan, resources, tile_size=tile_size)
    assert renderer.allocated_bytes == estimate_vram_bytes(plan, tile_size)
    assert renderer.textures_in_use == 0


def test_bad_inputs_are_reported(renderer: HeadlessRenderer) -> None:
    plan = passthrough_plan(8, 8)
    with pytest.raises(RenderError, match=r"no image given for resource 'in\.png'"):
        renderer.render_full_frame(plan, {})
    with pytest.raises(RenderError, match="uint8"):
        renderer.render_full_frame(plan, {"in.png": np.zeros((8, 8, 3), np.uint8)})
    no_uniforms = make_plan(8, 8, make_pass("paper", "paper_stock@1"))
    with pytest.raises(RenderError, match="expects"):
        renderer.render_full_frame(no_uniforms, {})
    no_output = make_plan(8, 8, make_pass("src", "image_source@1"))
    with pytest.raises(RenderError, match="OUTPUT"):
        renderer.render_full_frame(no_output, {"in.png": quadrant_image(8, 8)})
    assert renderer.textures_in_use == 0


def test_replacing_a_resource_changes_the_output(renderer: HeadlessRenderer) -> None:
    plan = passthrough_plan(8, 8)
    for size, color in ((8, (1, 2, 3)), (8, (4, 5, 6)), (5, (7, 8, 9))):
        out = renderer.render_full_frame(plan, {"in.png": solid_image(size, size, color)})
        assert out[3, 3].tolist() == [*color, 255]


def test_close_releases_every_gl_object(
    renderer: HeadlessRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[Any] = []
    for name in ("texture", "framebuffer", "program", "vertex_array"):
        original = getattr(moderngl.Context, name)

        def record(*args: Any, _original: Any = original, **kwargs: Any) -> Any:  # noqa: ANN401
            created.append(_original(*args, **kwargs))
            return created[-1]

        monkeypatch.setattr(moderngl.Context, name, record)
    plan = fixture_plan("riso-dot-gain-3.inkplan.json")
    resources = _resources(plan, photo_image(64, 64))
    with HeadlessRenderer() as second:
        tiled = second.render_tiled(plan, resources)
        # Two live contexts do not disturb each other.
        _assert_identical(renderer.render_full_frame(plan, resources), tiled)
        _assert_identical(second.render_full_frame(plan, resources), tiled)
    assert len(created) > 20
    own = [o for o in created if o.ctx is second._ctx]
    assert own
    assert all(type(o.mglo).__name__ == "InvalidObject" for o in own)
    second.close()  # idempotent
    with pytest.raises(RenderError, match="closed"):
        second.render_full_frame(plan, resources)
    renderer.render_full_frame(plan, resources)  # the first context still works
