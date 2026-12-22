"""Golden-image regression harness (docs/architecture.md, section 6.3).

`tests/golden/manifest.json` lists the fixtures. After an intended change to
the output, run `uv run pytest tests/test_golden.py --update-golden` and
review the PNG diff like code.
"""

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image as PilImage

from helpers import DOT_GAIN_GRAPH, RISO_GRAPH, needs_node, print_plate
from inkgraph_cli.executor import HeadlessRenderer, Image
from inkgraph_cli.images import load_image, save_png
from inkgraph_cli.metrics import DEFAULT_MIN_PSNR, DEFAULT_MIN_SSIM, compare_images
from inkgraph_cli.plan import Canvas, ExecutionPlan, compile_graph, load_plan

GOLDEN = Path(__file__).parent / "golden"
PLATES: Mapping[str, Callable[[int, int], Image]] = {"print_plate": print_plate}


@dataclass(frozen=True, slots=True)
class GoldenFixture:
    """One manifest entry. Paths are relative to the manifest."""

    name: str
    plan: str
    input_plate: str
    canvas: Canvas
    tile_size: int
    min_psnr: float
    min_ssim: float
    expected_png: str

    def load_plan(self) -> ExecutionPlan:
        return load_plan(GOLDEN / self.plan)

    @property
    def expected_path(self) -> Path:
        return GOLDEN / self.expected_png


def _load_manifest() -> list[GoldenFixture]:
    entries: list[dict[str, Any]] = json.loads((GOLDEN / "manifest.json").read_text())["fixtures"]
    for entry in entries:
        entry["canvas"] = Canvas(**entry["canvas"])
    return [GoldenFixture(**entry) for entry in entries]


FIXTURES = _load_manifest()
each_fixture = pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.name)


@each_fixture
def test_golden(
    renderer: HeadlessRenderer, fixture: GoldenFixture, update_golden: bool, tmp_path: Path
) -> None:
    plan = fixture.load_plan()
    plate = PLATES[fixture.input_plate](fixture.canvas.width, fixture.canvas.height)
    resources = dict.fromkeys(plan.image_uris, plate)
    actual = renderer.render_full_frame(plan, resources)

    # Invariant 4 comes first, so --update-golden cannot record a tiling bug.
    tiled = renderer.render_tiled(plan, resources, tile_size=fixture.tile_size)
    self_check = compare_images(actual, tiled)
    assert (self_check.psnr, self_check.differing_pixels) == (math.inf, 0), self_check
    assert (actual[..., 3] == 255).all()  # the PNGs store RGB only

    if update_golden:
        PilImage.fromarray(actual[..., :3]).save(fixture.expected_path, optimize=True)
    result = compare_images(
        load_image(fixture.expected_path),
        actual,
        min_psnr=fixture.min_psnr,
        min_ssim=fixture.min_ssim,
    )
    if not result.passed:
        save_png(tmp_path / "actual.png", actual)
        pytest.fail(f"{fixture.expected_path} does not match {tmp_path / 'actual.png'}: {result}")


# ---------------------------------------------------------------------------
# Checks on the harness itself (no GPU)
# ---------------------------------------------------------------------------


@each_fixture
def test_manifest_matches_its_files(fixture: GoldenFixture) -> None:
    canvas = fixture.canvas
    assert fixture.load_plan().canvas == canvas
    assert load_image(fixture.expected_path).shape == (canvas.height, canvas.width, 4)
    # One tile that covers the canvas would make the invariant 4 check trivial.
    assert fixture.tile_size < min(canvas.width, canvas.height)
    assert fixture.min_psnr >= DEFAULT_MIN_PSNR
    assert fixture.min_ssim >= DEFAULT_MIN_SSIM


def test_every_golden_file_is_listed() -> None:
    listed = {GOLDEN / path for f in FIXTURES for path in (f.plan, f.expected_png)}
    assert {*GOLDEN.glob("*.png"), *GOLDEN.glob("plans/*")} == listed
    assert len({f.name for f in FIXTURES}) == len(FIXTURES)


def _shift_red(image: Image) -> Image:
    shifted = image.copy()
    shifted[..., 0] = np.roll(image[..., 0], 1, axis=1)
    return shifted


@each_fixture
@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(_shift_red, id="red-channel-shifted-1px"),
        pytest.param(lambda image: image[::-1], id="upside-down"),
        pytest.param(lambda image: image[:, ::-1], id="mirrored"),
        pytest.param(lambda image: image[..., [2, 1, 0, 3]], id="bgr"),
    ],
)
def test_corrupted_golden_fails(fixture: GoldenFixture, corrupt: Callable[[Image], Image]) -> None:
    """The thresholds are tight enough to reject typical render bugs."""
    expected = load_image(fixture.expected_path)
    thresholds = {"min_psnr": fixture.min_psnr, "min_ssim": fixture.min_ssim}
    assert compare_images(expected, expected.copy(), **thresholds).passed
    assert not compare_images(expected, corrupt(expected), **thresholds).passed


@needs_node
@pytest.mark.parametrize(
    ("name", "graph_path", "canvas", "params"),
    [
        ("two-color-riso-256", RISO_GRAPH, (256, 256), {"paper": {"grain": 0}}),
        ("two-color-riso-edge-293", RISO_GRAPH, (293, 211), {"paper": {"grain": 0}}),
        (
            "riso-dot-gain-2-256",
            DOT_GAIN_GRAPH,
            (256, 256),
            {"paper": {"grain": 0}, "gain_blue": {"iterations": 2}},
        ),
        ("riso-dot-gain-3-grain-64", DOT_GAIN_GRAPH, (64, 64), {}),
    ],
)
def test_golden_plans_are_current(
    name: str, graph_path: Path, canvas: tuple[int, int], params: dict[str, dict[str, Any]]
) -> None:
    """Each golden plan is a repo graph with another canvas size and these params."""
    graph = json.loads(graph_path.read_text())
    graph["canvas"] = {"width": canvas[0], "height": canvas[1]}
    for node in graph["nodes"]:
        node["params"] |= params.get(node["id"], {})
    fixture = next(f for f in FIXTURES if f.name == name)
    assert compile_graph(json.dumps(graph)) == fixture.load_plan()
