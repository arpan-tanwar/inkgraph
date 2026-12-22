from fractions import Fraction
from pathlib import Path

import pytest

from inkgraph_cli.images import build_png16_cmd
from inkgraph_cli.video import build_decode_cmd, build_encode_cmd, parse_fps

NTSC_FILM = Fraction(24000, 1001)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("24000/1001", NTSC_FILM),
        ("30", Fraction(30)),
        (" 25/1 ", Fraction(25)),
        ("60000/2002", Fraction(30000, 1001)),
    ],
)
def test_parse_fps(text: str, expected: Fraction) -> None:
    assert parse_fps(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "0", "0/1", "24/0", "-24", "24/-1", "23.976", "abc", "24/", "/2", "1/2/3", "1e3", "٣"],
)
def test_parse_fps_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="invalid frame rate"):
        parse_fps(text)


def test_encode_command() -> None:
    assert build_encode_cmd(Path("out.mp4"), width=2048, height=1024, fps=NTSC_FILM) == [
        *("ffmpeg", "-hide_banner", "-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgba", "-s", "2048x1024"),
        *("-framerate", "24000/1001", "-i", "-"),
        *("-vf", "vflip,setparams=color_primaries=bt709:color_trc=bt709"),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16"),
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-color_range", "tv", "out.mp4"),
    ]


@pytest.mark.parametrize(
    ("name", "codec", "pix_fmt"),
    [("out.mov", "prores_ks", "yuva444p10le"), ("out.mp4", "libx264", "yuv420p10le")],
)
def test_encode_command_16_bit(name: str, codec: str, pix_fmt: str) -> None:
    command = build_encode_cmd(Path(name), width=64, height=32, fps=Fraction(24), bit_depth=16)
    before, after = command[: command.index("-i")], command[command.index("-i") :]
    assert before[before.index("-pix_fmt") + 1] == "rgba64le"
    assert before[before.index("-framerate") + 1] == "24"
    assert after[after.index("-vf") + 1].startswith("vflip,")
    assert after[after.index("-c:v") + 1] == codec
    assert after[after.index("-pix_fmt") + 1] == pix_fmt


def test_decode_command() -> None:
    command = build_decode_cmd(Path("in.mp4"), width=640, height=360, fps=NTSC_FILM, max_frames=5)
    assert command == [
        *("ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", "in.mp4"),
        *("-map", "0:v:0", "-vf", "fps=24000/1001,scale=640:360", "-frames:v", "5"),
        *("-f", "rawvideo", "-pix_fmt", "rgba", "-"),
    ]
    assert "vflip" not in " ".join(command)  # kernels flip source images themselves
    unlimited = build_decode_cmd(Path("in.mp4"), width=640, height=360, fps=NTSC_FILM)
    assert "-frames:v" not in unlimited


def test_png16_command() -> None:
    command = build_png16_cmd(Path("out.png"), 10, 20)
    assert command[command.index("-s") + 1] == "10x20"
    assert "rgba64le" in command
    assert "vflip" not in command  # stills are flipped by the renderer
