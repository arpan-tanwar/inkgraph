import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PilImage
from typer.testing import CliRunner

from helpers import (
    FIXTURES,
    RISO_GRAPH,
    make_pass,
    needs_ffmpeg,
    needs_node,
    photo_image,
    plan_json,
    quadrant_image,
)
from inkgraph_cli.cli import app
from inkgraph_cli.executor import HeadlessRenderer
from inkgraph_cli.images import load_image
from inkgraph_cli.plan import load_plan

runner = CliRunner()
RISO_PLAN = str(FIXTURES / "two-color-riso.inkplan.json")


@pytest.fixture
def passthrough(tmp_path: Path) -> str:
    passes = [make_pass("src", "image_source@1"), make_pass("out", "output@1", {"in": "src"})]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan_json(60, 40, passes)))
    return str(path)


@pytest.fixture
def quadrants(tmp_path: Path) -> str:
    path = tmp_path / "in.png"
    PilImage.fromarray(quadrant_image(60, 40)).save(path)
    return str(path)


def test_inspect_text() -> None:
    result = runner.invoke(app, ["inspect", RISO_PLAN])
    assert result.exit_code == 0, result.output
    assert "2048 x 2048" in result.stdout
    assert "92.00 MiB full-frame, 2.08 MiB in 256 px tiles" in result.stdout
    assert re.search(r"misreg_blue +riso_misregister@1 +R8 +2 +0 +[0-9a-f]{16}", result.stdout)


def test_inspect_json() -> None:
    result = runner.invoke(app, ["inspect", RISO_PLAN, "--json", "--tile-size", "128"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["canvas"] == {"width": 2048, "height": 2048}
    assert report["tileSize"] == 128
    assert report["vramBytes"]["tiled"] < report["vramBytes"]["fullFrame"]
    assert (report["passes"][-1]["node"], report["passes"][-1]["format"]) == ("out", "RGBA8")


@needs_node
def test_inspect_compiles_graphs() -> None:
    from_graph = runner.invoke(app, ["inspect", str(RISO_GRAPH), "--json"])
    from_plan = runner.invoke(app, ["inspect", RISO_PLAN, "--json"])
    assert from_graph.exit_code == 0, from_graph.output
    assert json.loads(from_graph.stdout) == json.loads(from_plan.stdout)


def test_errors_have_no_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "inkplan", "version": 9}')
    result = runner.invoke(app, ["inspect", str(bad)])
    assert result.exit_code == 1
    assert "error: plan: unsupported version 9" in result.stderr


@pytest.mark.usefixtures("renderer")
@pytest.mark.parametrize("extra", [[], ["--tiled", "--tile-size", "16"]])
def test_render_image_is_upright(
    passthrough: str, quadrants: str, tmp_path: Path, extra: list[str]
) -> None:
    out = tmp_path / "out.png"
    result = runner.invoke(
        app, ["render-image", passthrough, "-i", quadrants, "-o", str(out), *extra]
    )
    assert result.exit_code == 0, result.output
    with PilImage.open(out) as image:
        assert (image.format, image.mode, image.size) == ("PNG", "RGBA", (60, 40))
        np.testing.assert_array_equal(np.asarray(image), quadrant_image(60, 40))


@needs_ffmpeg
def test_render_image_16_bit(renderer: HeadlessRenderer, tmp_path: Path) -> None:
    source, out = tmp_path / "in.png", tmp_path / "out.png"
    PilImage.fromarray(photo_image(70, 50)).save(source)
    plan_path = FIXTURES / "riso-dot-gain-2.inkplan.json"
    result = runner.invoke(
        app,
        ["render-image", str(plan_path), "-i", str(source), "-o", str(out), "--bit-depth", "16"],
    )
    assert result.exit_code == 0, result.output

    plan = load_plan(plan_path)
    resources = dict.fromkeys(plan.image_uris, load_image(source))
    expected = renderer.render_full_frame(plan, resources, bit_depth=16)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "rgba64le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    np.testing.assert_array_equal(np.frombuffer(decoded, "<u2").reshape(500, 700, 4), expected)
    assert (expected % 257 != 0).any()  # real 16-bit values, not widened 8-bit ones


def test_render_image_usage_errors(passthrough: str, quadrants: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.png")
    for args, message in (
        (["-o", out], "ImageSource"),
        (["-i", quadrants, "-o", out, "--bit-depth", "10"], "8 or 16"),
        (["-i", quadrants, "-o", str(tmp_path / "out.jpg")], ".png"),
    ):
        result = runner.invoke(app, ["render-image", passthrough, *args])
        assert result.exit_code == 2, result.output
        assert message in result.stderr


def test_render_video_rejects_inexact_fps(passthrough: str, quadrants: str) -> None:
    result = runner.invoke(
        app, ["render-video", passthrough, "-i", quadrants, "-o", "x.mp4", "--fps", "23.976"]
    )
    assert result.exit_code == 2
    assert "24000/1001" in result.stderr
