"""Reading `inkplan` files, and compiling `*.inkgraph.json` through `@inkgraph/graph-core`.

The plan is executed exactly as graph-core wrote it (invariant 2). Nothing
here sorts passes, checks port types, derives margins or computes content
keys. Parsing only checks that the document has the shape
`ExecutionPlanSchema` promises and that it is safe to execute as is.
"""

import json
import logging
import math
import re
import shutil
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from inkgraph_cli.errors import PlanError
from inkgraph_cli.shaders import get_kernel, resolve_repo_root

PLAN_FORMAT = "inkplan"
PLAN_VERSION = 1
IR_FORMAT = "inkgraph"
MAX_CANVAS_SIZE = 16384

TextureFormat = Literal["RGBA16F", "R8", "RGBA8", "RGBA16"]
TextureShape = tuple[TextureFormat, int, int]
"""Pool key: format, width, height."""
UniformValue = int | float | tuple[float, ...] | tuple[tuple[float, ...], ...]

BYTES_PER_PIXEL: Mapping[TextureFormat, int] = {"RGBA16F": 8, "R8": 1, "RGBA8": 4, "RGBA16": 8}

_NODE_ID = re.compile(r"[a-z][a-z0-9_]*")
_CONTENT_KEY = re.compile(r"[0-9a-f]{16}")
_FORMATS = {"rgba": "RGBA16F", "mask": "R8"}

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Canvas:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class PassOutput:
    type: Literal["rgba", "mask"]
    format: Literal["RGBA16F", "R8"]


@dataclass(frozen=True, slots=True)
class ExecutionPass:
    node: str
    kernel: str
    inputs: Mapping[str, str]
    """Input port -> node id of the earlier pass that produces it."""
    resources: Mapping[str, str]
    """Resource key -> URI. Empty when the plan omits it."""
    uniforms: Mapping[str, UniformValue]
    output: PassOutput
    radius: int | None
    """Sampling radius in pixels; `None` is unbounded."""
    margin: int | None
    """Required output margin; `None` for full-frame passes and for plans that predate margins."""
    full_frame: bool
    key: str | None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    canvas: Canvas
    passes: tuple[ExecutionPass, ...]

    @property
    def image_uris(self) -> tuple[str, ...]:
        """Distinct external resource URIs, in pass order."""
        return tuple(dict.fromkeys(uri for p in self.passes for uri in p.resources.values()))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _object(
    value: object, where: str, required: Collection[str], optional: Collection[str] = ()
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PlanError(f"{where}: expected an object")
    missing = [k for k in required if k not in value]
    if missing:
        raise PlanError(f"{where}: missing field(s) {', '.join(missing)}")
    unknown = [str(k) for k in value if k not in required and k not in optional]
    if unknown:
        raise PlanError(f"{where}: unknown field(s) {', '.join(unknown)}")
    return cast(dict[str, object], value)


def _int(value: object, where: str, low: int, high: int | None = None) -> int:
    if isinstance(value, float) and value.is_integer():  # JSON has one number type
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{where}: expected an integer, got {value!r}")
    if value < low or (high is not None and value > high):
        bounds = f">= {low}" if high is None else f"in [{low}, {high}]"
        raise PlanError(f"{where}: must be {bounds}, got {value}")
    return value


def _strings(value: object, where: str) -> Mapping[str, str]:
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise PlanError(f"{where}: expected an object of strings")
    return MappingProxyType(dict(value))


def _number(value: object, where: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise PlanError(f"{where}: expected a finite number, got {value!r}")
    return value


def _uniform(value: object, where: str) -> UniformValue:
    if not isinstance(value, list):
        return _number(value, where)
    if value and all(isinstance(row, list) for row in value):
        return tuple(tuple(_number(x, where) for x in row) for row in value)
    return tuple(_number(x, where) for x in value)


def _parse_pass(data: object, where: str) -> ExecutionPass:
    raw = _object(
        data,
        where,
        required=("node", "kernel", "inputs", "uniforms", "output", "radius", "key"),
        optional=("resources", "margin", "fullFrame"),
    )
    node = raw["node"]
    if not isinstance(node, str) or not _NODE_ID.fullmatch(node):
        raise PlanError(f"{where}.node: invalid node id {node!r}")
    where = f"{where} ({node})"

    kernel = raw["kernel"]
    if not isinstance(kernel, str) or not kernel:
        raise PlanError(f"{where}.kernel: expected a kernel id")

    uniforms = raw["uniforms"]
    if not isinstance(uniforms, dict):
        raise PlanError(f"{where}.uniforms: expected an object")

    output = _object(raw["output"], f"{where}.output", required=("type", "format"))
    if not isinstance(output["type"], str) or _FORMATS.get(output["type"]) != output["format"]:
        raise PlanError(f"{where}.output: expected rgba/RGBA16F or mask/R8, got {output}")

    key = raw["key"]
    if key is not None and not (isinstance(key, str) and _CONTENT_KEY.fullmatch(key)):
        raise PlanError(f"{where}.key: expected 16 lowercase hex digits or null, got {key!r}")

    radius = None if raw["radius"] is None else _int(raw["radius"], f"{where}.radius", 0)
    raw_margin = raw.get("margin")
    margin = None if raw_margin is None else _int(raw_margin, f"{where}.margin", 0)
    full_frame = raw.get("fullFrame", radius is None)
    if not isinstance(full_frame, bool):
        raise PlanError(f"{where}.fullFrame: expected a boolean")
    if radius is None and not full_frame:
        raise PlanError(f"{where}: an unbounded radius needs fullFrame: true")
    if full_frame and margin is not None:
        raise PlanError(f"{where}: a full-frame pass cannot have a margin")

    return ExecutionPass(
        node=node,
        kernel=kernel,
        inputs=_strings(raw["inputs"], f"{where}.inputs"),
        resources=_strings(raw.get("resources", {}), f"{where}.resources"),
        uniforms=MappingProxyType(
            {str(k): _uniform(v, f"{where}.uniforms.{k}") for k, v in uniforms.items()}
        ),
        output=PassOutput(
            type=cast(Literal["rgba", "mask"], output["type"]),
            format=cast(Literal["RGBA16F", "R8"], output["format"]),
        ),
        radius=radius,
        margin=margin,
        full_frame=full_frame,
        key=key,
    )


def _check_dataflow(passes: Sequence[ExecutionPass]) -> None:
    """Reject plans that cannot run in the order given, or that would show tile seams."""
    seen: dict[str, ExecutionPass] = {}
    for p in passes:
        if p.node in seen:
            raise PlanError(f"pass {p.node} appears more than once")
        for port, source in p.inputs.items():
            producer = seen.get(source)
            if producer is None:
                raise PlanError(f"pass {p.node}: {port} reads {source!r}, not an earlier pass")
            if p.full_frame and not producer.full_frame:
                raise PlanError(f"full-frame pass {p.node} reads the tiled pass {source}")
            if p.margin is not None and p.radius is not None and producer.margin is not None:
                needed = p.margin + p.radius
                if producer.margin < needed:
                    raise PlanError(
                        f"pass {source} has margin {producer.margin}, "
                        f"but {p.node} needs {needed}; tiles would show seams"
                    )
        seen[p.node] = p


def parse_plan(data: object) -> ExecutionPlan:
    """Validate a decoded `inkplan` document. Content keys are read, never computed."""
    if not isinstance(data, dict):
        raise PlanError("plan: expected a JSON object")
    # Format and version first: they explain every other mismatch.
    if data.get("format") != PLAN_FORMAT:
        raise PlanError(f"plan: expected format {PLAN_FORMAT!r}, got {data.get('format')!r}")
    version = data.get("version")
    if version != PLAN_VERSION or isinstance(version, bool):
        raise PlanError(f"plan: unsupported version {version!r} (expected {PLAN_VERSION})")
    raw = _object(data, "plan", required=("format", "version", "canvas", "passes"))

    canvas = _object(raw["canvas"], "canvas", required=("width", "height"))
    if not isinstance(raw["passes"], list) or not raw["passes"]:
        raise PlanError("passes: expected a non-empty array")
    passes = tuple(_parse_pass(p, f"passes[{i}]") for i, p in enumerate(raw["passes"]))
    _check_dataflow(passes)
    return ExecutionPlan(
        canvas=Canvas(
            width=_int(canvas["width"], "canvas.width", 1, MAX_CANVAS_SIZE),
            height=_int(canvas["height"], "canvas.height", 1, MAX_CANVAS_SIZE),
        ),
        passes=passes,
    )


def _read_json(path: Path) -> tuple[str, object]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PlanError(f"cannot read {path}: {error}") from error
    try:
        return text, json.loads(text)
    except json.JSONDecodeError as error:
        raise PlanError(f"{path} is not valid JSON: {error}") from error


def load_plan(path: Path) -> ExecutionPlan:
    return parse_plan(_read_json(path)[1])


# ---------------------------------------------------------------------------
# Compiling graphs with graph-core
# ---------------------------------------------------------------------------

# argv[1] is the file URL of graph-core's entry point; the graph text arrives on stdin.
_COMPILE_SCRIPT = """
import { readFileSync } from "node:fs";
const { compileGraph } = await import(process.argv[1]);
process.stdout.write(JSON.stringify(compileGraph(readFileSync(0, "utf8"))));
"""

_BUILD_COMMAND = ("npm", "run", "build", "--workspace=@inkgraph/graph-core")


def _run(command: Sequence[str], cwd: Path, stdin: str = "") -> str:
    executable = shutil.which(command[0])
    if executable is None:
        raise PlanError(f"{command[0]} is not on PATH; Node 22+ is needed to compile graph files")
    result = subprocess.run(
        [executable, *command[1:]],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-2000:]
        raise PlanError(f"{command[0]} exited with status {result.returncode}:\n{detail}")
    return result.stdout


def compile_graph(
    graph_text: str,
    repo_root: Path | None = None,
    *,
    build: bool = False,
    on_warning: Callable[[str], None] | None = None,
) -> ExecutionPlan:
    """Compile graph JSON with graph-core's `compileGraph`, in Node.

    Needs `packages/graph-core/dist/`. It is only built if `build` is true.
    Compiler warnings go to `on_warning` (default: this module's logger).
    """
    root = resolve_repo_root(repo_root)
    entry = root / "packages/graph-core/dist/index.js"
    if build:
        _run(_BUILD_COMMAND, root)
    if not entry.is_file():
        raise PlanError(
            f"{entry} does not exist, so the graph cannot be compiled. In {root} run "
            f"`npm install && {' '.join(_BUILD_COMMAND)}`, or pass --build."
        )
    stdout = _run(
        ("node", "--input-type=module", "-e", _COMPILE_SCRIPT, entry.as_uri()), root, graph_text
    )
    result: dict[str, Any] = json.loads(stdout)
    messages = [(d["severity"], f"{d['code']}: {d['message']}") for d in result["diagnostics"]]
    if not result["ok"]:
        errors = [text for severity, text in messages if severity == "error"]
        raise PlanError("graph does not compile:\n" + "\n".join(errors))
    warn = _log.warning if on_warning is None else on_warning
    for _, text in messages:
        warn(text)
    return parse_plan(result["plan"])


def load_or_compile(
    path: Path,
    repo_root: Path | None = None,
    *,
    build: bool = False,
    on_warning: Callable[[str], None] | None = None,
) -> ExecutionPlan:
    """Load an `inkplan`, or compile an `inkgraph` document. The file's `format` decides."""
    text, data = _read_json(path)
    format_ = data.get("format") if isinstance(data, dict) else None
    if format_ == PLAN_FORMAT:
        return parse_plan(data)
    if format_ == IR_FORMAT:
        return compile_graph(text, repo_root, build=build, on_warning=on_warning)
    raise PlanError(f"{path}: expected format {PLAN_FORMAT!r} or {IR_FORMAT!r}, got {format_!r}")


# ---------------------------------------------------------------------------
# Texture lifetimes (section 5.2)
# ---------------------------------------------------------------------------


def releases_after(plan: ExecutionPlan, group: Sequence[int]) -> dict[int, tuple[int, ...]]:
    """For each pass index in `group`, the producers whose last reader within `group` it is."""
    index_of = {p.node: i for i, p in enumerate(plan.passes)}
    last_reader: dict[int, int] = {}
    for i in group:
        for source in plan.passes[i].inputs.values():
            last_reader[index_of[source]] = i
    result: dict[int, list[int]] = {i: [] for i in group}
    for producer, reader in sorted(last_reader.items()):
        result[reader].append(producer)
    return {i: tuple(p) for i, p in result.items()}


@dataclass(frozen=True, slots=True)
class TileLayout:
    """How a tiled render splits the plan and how large each texture is."""

    full_frame: tuple[int, ...]
    """Barrier passes, rendered once at canvas size."""
    tiled: tuple[int, ...]
    margins: Mapping[int, int]
    """Margin each tiled pass renders at (its input margin, for ping-pong passes)."""
    crop_margins: Mapping[int, int]
    """Barrier pass -> margin of the per-tile crop its tiled consumers read."""


def tile_layout(plan: ExecutionPlan) -> TileLayout:
    index_of = {p.node: i for i, p in enumerate(plan.passes)}
    margins: dict[int, int] = {}
    crops: dict[int, int] = {}
    for i, p in enumerate(plan.passes):
        if p.full_frame:
            continue
        if p.margin is None or p.radius is None:
            raise PlanError(
                f"pass {p.node} has no margin, so the plan cannot be tiled; "
                "recompile it with a current graph-core"
            )
        input_margin = p.margin + p.radius
        # Every ping-pong iteration renders at the input's size: the valid region
        # shrinks by the stencil reach per step until exactly `margin` is left.
        margins[i] = input_margin if get_kernel(p.kernel).ping_pong else p.margin
        for source in p.inputs.values():
            j = index_of[source]
            if plan.passes[j].full_frame:
                crops[j] = max(crops.get(j, 0), input_margin)
    return TileLayout(
        full_frame=tuple(i for i, p in enumerate(plan.passes) if p.full_frame),
        tiled=tuple(margins),
        margins=margins,
        crop_margins=crops,
    )


def pass_format(p: ExecutionPass, bit_depth: int = 8) -> TextureFormat:
    """Storage format of a pass output. The display pass is UNORM at the requested bit depth."""
    if get_kernel(p.kernel).output_type == "display":
        return "RGBA8" if bit_depth == 8 else "RGBA16"
    return p.output.format


def ping_pong_iterations(p: ExecutionPass) -> int:
    """Number of draws a pass issues: 1, or the ping-pong iteration count."""
    name = get_kernel(p.kernel).iterations_uniform
    if name is None:
        return 1
    value = p.uniforms.get(name)
    if not isinstance(value, int) or value < 1:
        raise PlanError(f"pass {p.node}: {name} must be a positive integer, got {value!r}")
    return value


def check_tile_size(tile_size: int) -> None:
    if tile_size < 1:
        raise PlanError(f"tile size must be a positive integer, got {tile_size}")


def estimate_vram_bytes(plan: ExecutionPlan, tile_size: int | None = None) -> int:
    """GPU bytes of the render targets an 8-bit render allocates.

    Replays the executor's acquire/release order against counters, so it
    equals what `HeadlessRenderer` really allocates for its pool: full-frame,
    or tiled if `tile_size` is given. Uploaded source images are not included.
    """
    in_use: dict[TextureShape, int] = {}
    allocated: dict[TextureShape, int] = {}
    live: dict[int, TextureShape] = {}

    def acquire(shape: TextureShape) -> TextureShape:
        in_use[shape] = in_use.get(shape, 0) + 1
        allocated[shape] = max(allocated.get(shape, 0), in_use[shape])
        return shape

    index_of = {p.node: i for i, p in enumerate(plan.passes)}
    full = (plan.canvas.width, plan.canvas.height)

    def run(group: Sequence[int], layout: TileLayout | None, tile: int) -> None:
        releases = releases_after(plan, group)
        crops: dict[int, TextureShape] = {}
        for i in group:
            p = plan.passes[i]
            size = full
            if layout is not None:
                size = (tile + 2 * layout.margins[i],) * 2
                for j in dict.fromkeys(index_of[s] for s in p.inputs.values()):
                    if j in layout.crop_margins and j not in crops:
                        side = tile + 2 * layout.crop_margins[j]
                        crops[j] = acquire((pass_format(plan.passes[j]), side, side))
            live[i] = acquire((pass_format(p), *size))
            if ping_pong_iterations(p) > 1:
                in_use[acquire(live[i])] -= 1
            for j in releases[i]:
                if j in crops:
                    in_use[crops.pop(j)] -= 1
                elif j not in kept:
                    in_use[live.pop(j)] -= 1

    kept: Collection[int] = ()
    if tile_size is None:
        run(range(len(plan.passes)), None, 0)
    else:
        check_tile_size(tile_size)
        layout = tile_layout(plan)
        kept = layout.crop_margins.keys()
        run(layout.full_frame, None, 0)
        run(layout.tiled, layout, tile_size)
    return sum(BYTES_PER_PIXEL[f] * w * h * n for (f, w, h), n in allocated.items())
