"""The `inkgraph` command."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from inkgraph_cli.errors import InkgraphError
from inkgraph_cli.executor import DEFAULT_TILE_SIZE, BitDepth, HeadlessRenderer
from inkgraph_cli.images import load_image, save_png
from inkgraph_cli.plan import ExecutionPlan, estimate_vram_bytes, load_or_compile, pass_format
from inkgraph_cli.video import DEFAULT_CRF, parse_fps, render_video

app = typer.Typer(
    help="Render INKGRAPH graphs and plans without a browser.",
    no_args_is_help=True,
    add_completion=False,
)

GraphPath = Annotated[
    Path,
    typer.Argument(
        exists=True, dir_okay=False, help="A compiled inkplan JSON file, or a *.inkgraph.json."
    ),
]
TileSize = Annotated[int, typer.Option(min=1, help="Tile edge length in pixels.")]
Tiled = Annotated[bool, typer.Option("--tiled", help="Render tile by tile (less VRAM).")]
Build = Annotated[
    bool, typer.Option("--build", help="Build graph-core's dist/ first (graph files only).")
]


@contextmanager
def _friendly_errors() -> Iterator[None]:
    try:
        yield
    except InkgraphError as error:
        typer.secho(f"error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from error


def _load(path: Path, build: bool) -> ExecutionPlan:
    def warn(message: str) -> None:
        typer.secho(f"warning: {message}", fg=typer.colors.YELLOW, err=True)

    return load_or_compile(path, build=build, on_warning=warn)


def _mib(size: int) -> str:
    return f"{size / 2**20:.2f} MiB"


@app.command()
def inspect(
    path: GraphPath,
    tile_size: TileSize = DEFAULT_TILE_SIZE,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    build: Build = False,
) -> None:
    """Show a plan's passes and the render-target memory it needs."""
    with _friendly_errors():
        plan = _load(path, build)
        full = estimate_vram_bytes(plan)
        tiled = estimate_vram_bytes(plan, tile_size)
    if as_json:
        report = {
            "canvas": {"width": plan.canvas.width, "height": plan.canvas.height},
            "resources": list(plan.image_uris),
            "tileSize": tile_size,
            "vramBytes": {"fullFrame": full, "tiled": tiled},
            "passes": [
                {
                    "node": p.node,
                    "kernel": p.kernel,
                    "inputs": dict(p.inputs),
                    "format": pass_format(p),
                    "radius": p.radius,
                    "margin": p.margin,
                    "fullFrame": p.full_frame,
                    "key": p.key,
                }
                for p in plan.passes
            ],
        }
        typer.echo(json.dumps(report, indent=2))
        return
    typer.echo(f"canvas     {plan.canvas.width} x {plan.canvas.height}")
    typer.echo(f"resources  {', '.join(plan.image_uris) or '-'}")
    typer.echo(f"vram       {_mib(full)} full-frame, {_mib(tiled)} in {tile_size} px tiles")
    typer.echo()
    node_width = max(4, *(len(p.node) for p in plan.passes))
    kernel_width = max(6, *(len(p.kernel) for p in plan.passes))
    typer.echo(
        f"{'#':>3}  {'NODE':<{node_width}}  {'KERNEL':<{kernel_width}}  "
        f"{'FORMAT':<7}  {'RADIUS':>6}  {'MARGIN':>6}  KEY"
    )
    for i, p in enumerate(plan.passes):
        radius = "inf" if p.radius is None else str(p.radius)
        margin = "full" if p.full_frame else "?" if p.margin is None else str(p.margin)
        typer.echo(
            f"{i:>3}  {p.node:<{node_width}}  {p.kernel:<{kernel_width}}  "
            f"{pass_format(p):<7}  {radius:>6}  {margin:>6}  {p.key or '-'}"
        )


@app.command("render-image")
def render_image(
    path: GraphPath,
    output: Annotated[Path, typer.Option("-o", "--output", help="Output PNG.")],
    image: Annotated[
        Path | None,
        typer.Option(
            "-i",
            "--input",
            exists=True,
            dir_okay=False,
            help="Image fed to every ImageSource, stretched to the canvas.",
        ),
    ] = None,
    tiled: Tiled = False,
    tile_size: TileSize = DEFAULT_TILE_SIZE,
    bit_depth: Annotated[int, typer.Option(help="Bits per channel: 8 or 16.")] = 8,
    build: Build = False,
) -> None:
    """Render one still to PNG."""
    depth: BitDepth
    if bit_depth == 8:
        depth = 8
    elif bit_depth == 16:
        depth = 16
    else:
        raise typer.BadParameter("must be 8 or 16", param_hint="--bit-depth")
    if output.suffix.lower() != ".png":
        raise typer.BadParameter("must end in .png", param_hint="--output")
    with _friendly_errors():
        plan = _load(path, build)
        if plan.image_uris and image is None:
            raise typer.BadParameter("the graph has an ImageSource", param_hint="--input")
        resources = {} if image is None else dict.fromkeys(plan.image_uris, load_image(image))
        with HeadlessRenderer() as renderer:
            if tiled:
                frame = renderer.render_tiled(plan, resources, tile_size=tile_size, bit_depth=depth)
            else:
                frame = renderer.render_full_frame(plan, resources, bit_depth=depth)
        save_png(output, frame)
    typer.echo(f"wrote {output} ({plan.canvas.width}x{plan.canvas.height}, {bit_depth}-bit)")


@app.command("render-video")
def render_video_command(
    path: GraphPath,
    video: Annotated[
        Path,
        typer.Option(
            "-i", "--input", exists=True, dir_okay=False, help="Video fed to every ImageSource."
        ),
    ],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output video, e.g. out.mp4.")],
    fps: Annotated[
        str | None,
        typer.Option(help="Frame rate, e.g. 24 or 24000/1001. Default: the input's."),
    ] = None,
    crf: Annotated[int, typer.Option(min=0, max=51, help="x264 quality; lower is better.")] = (
        DEFAULT_CRF
    ),
    tiled: Tiled = False,
    tile_size: TileSize = DEFAULT_TILE_SIZE,
    max_frames: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many frames.")
    ] = None,
    build: Build = False,
) -> None:
    """Render a video, frame by frame, to H.264. Audio is not copied."""
    try:
        rate = None if fps is None else parse_fps(fps)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--fps") from error
    with _friendly_errors():
        result = render_video(
            _load(path, build),
            video,
            output,
            fps=rate,
            crf=crf,
            tiled=tiled,
            tile_size=tile_size,
            max_frames=max_frames,
        )
    typer.echo(f"wrote {output} ({result.frames} frames at {result.fps} fps)")


if __name__ == "__main__":
    app()
