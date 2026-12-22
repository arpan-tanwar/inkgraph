"""Shared test data: fixture paths, hand-written plans and synthetic images."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inkgraph_cli.executor import Image
from inkgraph_cli.plan import ExecutionPlan, load_plan, parse_plan
from inkgraph_cli.shaders import get_kernel, resolve_repo_root

REPO_ROOT = resolve_repo_root()
FIXTURES = Path(__file__).parent / "fixtures"
RISO_GRAPH = REPO_ROOT / "packages/graph-core/tests/fixtures/two-color-riso.inkgraph.json"
DOT_GAIN_GRAPH = FIXTURES / "riso-dot-gain.inkgraph.json"

needs_node = pytest.mark.skipif(
    shutil.which("node") is None
    or not (REPO_ROOT / "packages/graph-core/dist/index.js").is_file()
    or not (REPO_ROOT / "packages/shader-lib/dist/index.js").is_file(),
    reason="needs node and built packages (npm install && npm run build --workspaces)",
)
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
)

RED = (1.0, 0.043735029256973465, 0.012286488356915872, 1.0)
"""#FF3B1D in linear light."""
BLUE = (0.012983032342173012, 0.05126945837404324, 1.0, 1.0)
WHITE = (1.0, 1.0, 1.0, 1.0)


def fixture_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text())
    return data


def fixture_plan(name: str) -> ExecutionPlan:
    return load_plan(FIXTURES / name)


def make_pass(
    node: str,
    kernel: str,
    inputs: dict[str, str] | None = None,
    uniforms: dict[str, Any] | None = None,
    **extra: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """A plan pass with radius 0 and margin 0."""
    mask = get_kernel(kernel).output_type == "mask"
    data: dict[str, Any] = {
        "node": node,
        "kernel": kernel,
        "inputs": inputs or {},
        "uniforms": uniforms or {},
        "output": {"type": "mask", "format": "R8"}
        if mask
        else {"type": "rgba", "format": "RGBA16F"},
        "radius": 0,
        "margin": 0,
        "fullFrame": False,
        "key": None,
    }
    if kernel == "image_source@1":
        data["resources"] = {"image": "in.png"}
    return data | extra


def plan_json(width: int, height: int, passes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "format": "inkplan",
        "version": 1,
        "canvas": {"width": width, "height": height},
        "passes": list(passes),
    }


def make_plan(width: int, height: int, *passes: dict[str, Any]) -> ExecutionPlan:
    # Through JSON text, so tuples become arrays as in a real file.
    return parse_plan(json.loads(json.dumps(plan_json(width, height, passes))))


def passthrough_plan(width: int, height: int) -> ExecutionPlan:
    """ImageSource -> OUTPUT."""
    return make_plan(
        width,
        height,
        make_pass("src", "image_source@1"),
        make_pass("out", "output@1", {"in": "src"}),
    )


def solid_image(width: int, height: int, rgb: tuple[int, int, int]) -> Image:
    image = np.empty((height, width, 4), np.uint8)
    image[:] = (*rgb, 255)
    return image


def quadrant_image(width: int, height: int) -> Image:
    """Top-left red, top-right green, bottom-left blue, bottom-right yellow."""
    image = solid_image(width, height, (255, 0, 0))
    image[: height // 2, width // 2 :, :3] = (0, 255, 0)
    image[height // 2 :, : width // 2, :3] = (0, 0, 255)
    image[height // 2 :, width // 2 :, :3] = (255, 255, 0)
    return image


def photo_image(width: int, height: int) -> Image:
    """Smooth color ramps plus fine noise, so every pass has real work to do."""
    y, x = np.mgrid[0:height, 0:width]
    u, v = x / width, y / height
    rgb = np.stack([u, 0.5 + 0.5 * np.sin(9 * u + 7 * v), v], axis=-1)
    rgb += np.random.default_rng(7).normal(0, 0.05, rgb.shape)
    image = solid_image(width, height, (0, 0, 0))
    image[..., :3] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    return image


def print_plate(width: int, height: int) -> Image:
    """Input for the golden images: a gray ramp, a color ramp and two overlapping ink solids.

    Integer math only, so every platform draws the same bytes. Most of it is
    blank stock, which keeps the golden PNGs small. No symmetry, so a flipped
    or rotated render cannot match.
    """
    y, x = np.mgrid[0:height, 0:width]
    image = solid_image(width, height, (255, 255, 255))
    ramp = y < height // 10
    image[ramp, :3] = (255 * x // (width - 1))[ramp, None]
    w, h = width // 6, height // 5
    patch = (x < w) & (y >= height - h)
    image[patch, 0] = (255 * x // w)[patch]
    image[patch, 1] = (255 * (height - 1 - y) // h)[patch]
    r = min(width, height) // 5
    image[(x - width // 3) ** 2 + (y - height // 2) ** 2 < r * r, :3] = (0xFF, 0x3B, 0x1D)
    image[abs(x - width // 2) + abs(y - 3 * height // 5) < r, :3] = (0x1E, 0x40, 0xFF)
    return image
