"""Video rendering: ffmpeg decode -> GPU -> ffmpeg encode, over raw pipes (section 6.2).

One frame is in flight at a time and no frame touches the disk. Pipe writes
block, so the encoder paces the GPU. Frames are piped bottom row first,
exactly as OpenGL reads them, and `-vf vflip` turns them upright in ffmpeg.
"""

import json
import re
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import IO, Any

import numpy as np

from inkgraph_cli.errors import RenderError, VideoError
from inkgraph_cli.executor import DEFAULT_TILE_SIZE, BitDepth, HeadlessRenderer
from inkgraph_cli.plan import ExecutionPlan

DEFAULT_CRF = 16

_FPS = re.compile(r"([0-9]+)(?:/([0-9]+))?")
_FFMPEG = ("ffmpeg", "-hide_banner", "-loglevel", "error")
# Raw frames carry no color tags. ffmpeg 8 copies primaries and transfer from the frames and
# ignores the output options for them, so the frames themselves have to be tagged.
_ENCODE_FILTER = "vflip,setparams=color_primaries=bt709:color_trc=bt709"


def parse_fps(fps_str: str) -> Fraction:
    """Parse an exact frame rate: `"24"` or `"24000/1001"`. Decimals are rejected as inexact."""
    match = _FPS.fullmatch(fps_str.strip())
    if match is None:
        raise ValueError(
            f"invalid frame rate {fps_str!r}: use an integer or an exact ratio such as 24000/1001"
        )
    numerator, denominator = int(match[1]), int(match[2] or 1)
    if numerator == 0 or denominator == 0:
        raise ValueError(f"invalid frame rate {fps_str!r}: must be greater than zero")
    return Fraction(numerator, denominator)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def build_probe_cmd(input_path: Path) -> list[str]:
    return [
        *("ffprobe", "-v", "error", "-select_streams", "v:0"),
        *("-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data"),
        *("-of", "json", str(input_path)),
    ]


def build_decode_cmd(
    input_path: Path, *, width: int, height: int, fps: Fraction, max_frames: int | None = None
) -> list[str]:
    """Decode to `rgba` frames, top row first, at a constant `fps` (frame n is at n / fps)."""
    limit = [] if max_frames is None else ["-frames:v", str(max_frames)]
    return [
        *_FFMPEG,
        *("-nostdin", "-i", str(input_path), "-map", "0:v:0"),
        # scale is a no-op normally; it keeps the pipe in sync if the stream changes size.
        *("-vf", f"fps={fps},scale={width}:{height}"),
        *limit,
        *("-f", "rawvideo", "-pix_fmt", "rgba", "-"),
    ]


def build_encode_cmd(
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: Fraction,
    crf: int = DEFAULT_CRF,
    bit_depth: BitDepth = 8,
) -> list[str]:
    """Encode bottom-up `rgba` / `rgba64le` frames from stdin.

    8-bit input becomes H.264 4:2:0. 16-bit input becomes ProRes 4444 in a
    `.mov`, or 10-bit H.264 in any other container.
    """
    if bit_depth == 16 and output_path.suffix.lower() == ".mov":
        codec = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    else:
        pix_fmt = "yuv420p" if bit_depth == 8 else "yuv420p10le"
        codec = ["-c:v", "libx264", "-pix_fmt", pix_fmt, "-crf", str(crf)]
    return [
        *_FFMPEG,
        *("-y", "-f", "rawvideo", "-pix_fmt", "rgba" if bit_depth == 8 else "rgba64le"),
        *("-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-"),
        *("-vf", _ENCODE_FILTER),
        *codec,
        # Without these ffmpeg converts with BT.601 and leaves the file untagged, so players
        # that assume BT.709 shift the spot colors (#FF3B1D decodes as #FF4A18).
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-color_range", "tv", str(output_path)),
    ]


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VideoInfo:
    width: int
    """Display size, after the rotation ffmpeg applies when decoding."""
    height: int
    fps: Fraction


def probe_video(path: Path) -> VideoInfo:
    try:
        result = subprocess.run(
            build_probe_cmd(path), capture_output=True, encoding="utf-8", check=False
        )
    except FileNotFoundError as error:
        raise VideoError("ffprobe is not on PATH") from error
    if result.returncode != 0:
        raise VideoError(f"cannot read video {path}:\n{result.stderr.strip()}")
    streams: list[dict[str, Any]] = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise VideoError(f"{path} has no video stream")
    stream = streams[0]
    width, height = int(stream["width"]), int(stream["height"])
    rotation = sum(int(d.get("rotation", 0)) for d in stream.get("side_data_list", []))
    if rotation % 180 != 0:
        width, height = height, width
    for name in ("avg_frame_rate", "r_frame_rate"):
        with suppress(ValueError):
            return VideoInfo(width, height, parse_fps(stream.get(name, "")))
    raise VideoError(f"{path} does not state a frame rate; pass one explicitly")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VideoResult:
    frames: int
    fps: Fraction


def _spawn(command: list[str], *, stdin: int, stdout: int, stderr: IO[bytes]) -> "Process":
    try:
        return subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=stderr)
    except FileNotFoundError as error:
        raise VideoError(f"{command[0]} is not on PATH") from error


Process = subprocess.Popen[bytes]


def _check_exit(process: Process, stderr: IO[bytes], what: str) -> None:
    code = process.wait()
    if code != 0:
        stderr.seek(0)
        detail = stderr.read().decode(errors="replace").strip()[-2000:]
        raise VideoError(f"ffmpeg {what} failed with status {code}:\n{detail}")


def render_video(
    plan: ExecutionPlan,
    input_path: Path,
    output_path: Path,
    *,
    fps: Fraction | None = None,
    crf: int = DEFAULT_CRF,
    tiled: bool = False,
    tile_size: int = DEFAULT_TILE_SIZE,
    max_frames: int | None = None,
    bit_depth: BitDepth = 8,
    renderer: HeadlessRenderer | None = None,
) -> VideoResult:
    """Run every frame of `input_path` through `plan` and encode the result (video only, no audio).

    The frame feeds every image resource of the plan. `fps` defaults to the
    source's rate; another value resamples the source, keeping its duration.
    The output appears under its final name only once encoding has succeeded.
    A `renderer` passed in is left open.
    """
    if not plan.image_uris:
        raise RenderError("the plan has no ImageSource, so there is nothing to feed frames to")
    if max_frames is not None and max_frames < 1:
        raise RenderError(f"max_frames must be at least 1, got {max_frames}")
    if not 0 <= crf <= 51:
        raise RenderError(f"crf must be in [0, 51], got {crf}")
    width, height = plan.canvas.width, plan.canvas.height
    prores = bit_depth == 16 and output_path.suffix.lower() == ".mov"
    if not prores and (width % 2 or height % 2):
        raise RenderError(f"4:2:0 video needs an even canvas size, got {width}x{height}")

    info = probe_video(input_path)
    rate = info.fps if fps is None else fps
    output_path = output_path.absolute()
    partial = output_path.with_name(f".{output_path.stem}.partial{output_path.suffix}")
    decode = build_decode_cmd(
        input_path.absolute(), width=info.width, height=info.height, fps=rate, max_frames=max_frames
    )
    encode = build_encode_cmd(
        partial, width=width, height=height, fps=rate, crf=crf, bit_depth=bit_depth
    )

    source = np.empty((info.height, info.width, 4), np.uint8)
    buffer = memoryview(source).cast("B")
    owned = HeadlessRenderer() if renderer is None else None
    gpu = renderer or owned
    assert gpu is not None
    processes: list[Process] = []
    frames = 0
    # stderr goes to files, not pipes: an undrained pipe could fill up and deadlock.
    with TemporaryFile() as decode_log, TemporaryFile() as encode_log:
        try:
            decoder = _spawn(
                decode, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=decode_log
            )
            processes.append(decoder)
            encoder = _spawn(
                encode, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encode_log
            )
            processes.append(encoder)
            assert decoder.stdout is not None
            assert encoder.stdin is not None

            resources = dict.fromkeys(plan.image_uris, source)
            while (count := decoder.stdout.readinto(buffer)) == len(buffer):  # type: ignore[attr-defined]
                if tiled:
                    frame = gpu.render_tiled(
                        plan,
                        resources,
                        tile_size=tile_size,
                        flip_output=False,
                        bit_depth=bit_depth,
                    )
                else:
                    frame = gpu.render_full_frame(
                        plan, resources, flip_output=False, bit_depth=bit_depth
                    )
                try:
                    encoder.stdin.write(frame.data)
                except BrokenPipeError:
                    _check_exit(encoder, encode_log, "encoding")
                    raise
                frames += 1
            _check_exit(decoder, decode_log, "decoding")
            if count != 0:
                raise VideoError(f"{input_path}: the last decoded frame is truncated")
            if frames == 0:
                raise VideoError(f"{input_path} contains no frames")
            with suppress(BrokenPipeError):  # the exit status below explains it
                encoder.stdin.close()
            _check_exit(encoder, encode_log, "encoding")
            partial.replace(output_path)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        with suppress(OSError):  # flushing into a dead process
                            stream.close()
            partial.unlink(missing_ok=True)
            if owned is not None:
                owned.close()
    return VideoResult(frames=frames, fps=rate)
