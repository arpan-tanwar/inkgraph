"""Still image input and output."""

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image as PilImage
from PIL import ImageOps

from inkgraph_cli.errors import RenderError, VideoError
from inkgraph_cli.executor import Frame, Image


def load_image(path: Path) -> Image:
    """Decode to RGBA8, straight alpha, top row first, with EXIF orientation applied.

    Like the studio's `decodeImageFile`, this keeps the encoded sRGB bytes and
    applies no color-space conversion.
    """
    try:
        with PilImage.open(path) as source:
            image = ImageOps.exif_transpose(source)
            if image.mode.startswith("I;16"):  # Pillow would clip instead of scaling
                image = PilImage.fromarray((np.asarray(image) // 257).astype(np.uint8))
            return np.array(image.convert("RGBA"))
    except OSError as error:
        raise RenderError(f"cannot read image {path}: {error}") from error


def build_png16_cmd(output_path: Path, width: int, height: int) -> list[str]:
    """ffmpeg command that writes one `rgba64le` frame from stdin as a 16-bit RGBA PNG."""
    return [
        *("ffmpeg", "-hide_banner", "-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgba64le", "-s", f"{width}x{height}", "-i", "-"),
        *("-frames:v", "1", "-c:v", "png", "-pix_fmt", "rgba64be", "-f", "image2"),
        *("-update", "1", str(output_path)),
    ]


def save_png(path: Path, frame: Frame) -> None:
    """Write an upright `(H, W, 4)` frame: 8-bit through Pillow, 16-bit through ffmpeg
    (Pillow has no 16-bit RGBA mode)."""
    if path.suffix.lower() != ".png":
        raise RenderError(f"stills are written as PNG, got {path.name}")
    if frame.dtype == np.uint8:
        try:
            PilImage.fromarray(frame).save(path)
        except OSError as error:
            raise RenderError(f"cannot write {path}: {error}") from error
        return
    height, width, _ = frame.shape
    command = build_png16_cmd(path.absolute(), width, height)
    try:
        result = subprocess.run(command, input=frame.tobytes(), capture_output=True, check=False)
    except FileNotFoundError as error:
        raise VideoError("ffmpeg is not on PATH; it is needed for 16-bit PNG output") from error
    if result.returncode != 0:
        raise VideoError(f"ffmpeg could not write {path}:\n{result.stderr.decode().strip()}")
