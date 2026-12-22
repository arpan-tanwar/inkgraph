"""End-to-end video tests: real ffmpeg processes on both sides of a real GL context."""

import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from helpers import (
    RED,
    WHITE,
    make_pass,
    make_plan,
    needs_ffmpeg,
    passthrough_plan,
    plan_json,
    quadrant_image,
    solid_image,
)
from inkgraph_cli.cli import app
from inkgraph_cli.errors import RenderError, VideoError
from inkgraph_cli.executor import HeadlessRenderer, Image
from inkgraph_cli.video import VideoInfo, probe_video, render_video

pytestmark = needs_ffmpeg

NTSC_FILM = Fraction(24000, 1001)


def _write_video(path: Path, frames: list[Image], *options: str) -> Path:
    """Lossless test clip at 24000/1001 fps."""
    height, width, _ = frames[0].shape
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"),
            *("-s", f"{width}x{height}", "-framerate", str(NTSC_FILM), "-i", "-"),
            *("-c:v", "ffv1", "-pix_fmt", "bgra", *options, str(path)),
        ],
        input=b"".join(f.tobytes() for f in frames),
        check=True,
    )
    return path


def _read_video(path: Path, width: int, height: int) -> Image:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, np.uint8).reshape(-1, height, width, 4)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    """Eight frames: the quadrant card, getting darker by 20 per frame."""
    card = quadrant_image(96, 64)
    frames = [card.copy() for _ in range(8)]
    for i, frame in enumerate(frames):
        frame[..., :3] = np.maximum(frame[..., :3].astype(int) - 20 * i, 0)
    return _write_video(tmp_path / "in.mkv", frames)


@pytest.mark.parametrize("tiled", [False, True])
def test_frames_are_upright_and_in_order(
    renderer: HeadlessRenderer, clip: Path, tmp_path: Path, tiled: bool
) -> None:
    out = tmp_path / "out.mp4"
    result = render_video(
        passthrough_plan(96, 64), clip, out, tiled=tiled, tile_size=32, renderer=renderer
    )
    assert (result.frames, result.fps) == (8, NTSC_FILM)
    assert probe_video(out) == VideoInfo(96, 64, NTSC_FILM)
    decoded = _read_video(out, 96, 64)
    assert len(decoded) == 8
    for i, frame in enumerate(decoded):
        level = 255 - 20 * i
        corners = [frame[16, 24, :3], frame[16, 72, :3], frame[48, 24, :3], frame[48, 72, :3]]
        expected = [(level, 0, 0), (0, level, 0), (0, 0, level), (level, level, 0)]
        np.testing.assert_allclose(corners, expected, atol=4)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.mkv", "out.mp4"]
    assert not renderer.closed


@pytest.mark.parametrize("method", ["render_full_frame", "render_tiled"])
def test_no_frame_touches_the_disk_while_streaming(
    renderer: HeadlessRenderer,
    clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """Look during the run too: a temporary frame file would be gone by the end of it."""
    render = getattr(renderer, method)
    seen: list[set[str]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        seen.append({p.name for p in tmp_path.rglob("*")})
        return render(*args, **kwargs)

    monkeypatch.setattr(renderer, method, spy)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    tiled = method == "render_tiled"
    render_video(
        passthrough_plan(96, 64), clip, tmp_path / "out.mp4", tiled=tiled, renderer=renderer
    )
    assert len(seen) == 8  # one GPU render per frame
    assert set().union(*seen) <= {"in.mkv", ".out.partial.mp4"}
    assert {p.name for p in tmp_path.rglob("*")} == {"in.mkv", "out.mp4"}


def test_max_frames_and_fps(renderer: HeadlessRenderer, clip: Path, tmp_path: Path) -> None:
    plan = passthrough_plan(96, 64)
    full, short = tmp_path / "full.mp4", tmp_path / "short.mp4"
    render_video(plan, clip, full, crf=0, renderer=renderer)
    assert render_video(plan, clip, short, crf=0, max_frames=3, renderer=renderer).frames == 3
    np.testing.assert_array_equal(_read_video(short, 96, 64), _read_video(full, 96, 64)[:3])
    # Twice the rate doubles the frames, not the speed.
    doubled = render_video(plan, clip, full, fps=2 * NTSC_FILM, renderer=renderer)
    assert doubled.frames == 16


def test_spot_red_survives_encoding(renderer: HeadlessRenderer, tmp_path: Path) -> None:
    ink = {"u_palette": [RED], "u_paletteCount": 1, "u_inkIndex": 0}
    plan = make_plan(
        64,
        64,
        make_pass("paper", "paper_stock@1", uniforms={"u_tone": WHITE, "u_grain": 0}),
        make_pass("src", "image_source@1"),
        make_pass("sep", "spot_separation@1", {"image": "src"}, ink),
        make_pass("ink", "ink_layer@1", {"base": "paper", "coverage": "sep"}, ink),
        make_pass("out", "output@1", {"in": "ink"}),
    )
    clip = _write_video(tmp_path / "red.mkv", [solid_image(64, 64, (0xFF, 0x3B, 0x1D))] * 2)
    out = tmp_path / "out.mp4"
    render_video(plan, clip, out, renderer=renderer)
    stream = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", out],
            capture_output=True,
            check=True,
        ).stdout
    )["streams"][0]
    assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
    tags = ("color_space", "color_primaries", "color_transfer", "color_range")
    assert [stream[tag] for tag in tags] == ["bt709", "bt709", "bt709", "tv"]
    np.testing.assert_allclose(_read_video(out, 64, 64)[0, 32, 32, :3], (255, 59, 29), atol=3)


def test_16_bit_prores(renderer: HeadlessRenderer, clip: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.mov"
    render_video(passthrough_plan(96, 64), clip, out, bit_depth=16, renderer=renderer)
    frame = _read_video(out, 96, 64)[0]
    np.testing.assert_allclose(frame[16, 24, :3], (255, 0, 0), atol=4)
    np.testing.assert_allclose(frame[48, 72, :3], (255, 255, 0), atol=4)


def test_encoder_failure_reports_stderr_and_keeps_the_old_file(
    renderer: HeadlessRenderer, clip: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.nosuchformat"
    out.write_text("precious")
    with pytest.raises(VideoError, match=r"(?s)encoding failed.*output format"):
        render_video(passthrough_plan(96, 64), clip, out, renderer=renderer)
    assert out.read_text() == "precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.mkv", "out.nosuchformat"]


def test_bad_requests(renderer: HeadlessRenderer, clip: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    with pytest.raises(RenderError, match="even canvas"):
        render_video(passthrough_plan(95, 64), clip, out, renderer=renderer)
    paper = make_plan(8, 8, make_pass("paper", "paper_stock@1"))
    with pytest.raises(RenderError, match="no ImageSource"):
        render_video(paper, clip, out, renderer=renderer)
    text = tmp_path / "notes.txt"
    text.write_text("not a video")
    with pytest.raises(VideoError, match="cannot read video"):
        render_video(passthrough_plan(96, 64), text, out, renderer=renderer)


@pytest.mark.usefixtures("renderer")
def test_render_video_command(clip: Path, tmp_path: Path) -> None:
    passes = [make_pass("src", "image_source@1"), make_pass("out", "output@1", {"in": "src"})]
    plan_path, out = tmp_path / "plan.json", tmp_path / "out.mp4"
    plan_path.write_text(json.dumps(plan_json(96, 64, passes)))
    args = ["render-video", str(plan_path), "-i", str(clip), "-o", str(out)]
    result = CliRunner().invoke(app, [*args, "--fps", "24", "--max-frames", "2"])
    assert result.exit_code == 0, result.output
    assert "(2 frames at 24 fps)" in result.stdout
    assert probe_video(out).fps == 24
