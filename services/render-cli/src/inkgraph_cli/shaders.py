"""Kernel metadata and desktop GLSL assembly.

`KERNELS` mirrors `packages/shader-lib/src/manifest.ts`; a contract test
compares the two field by field. GLSL is always read from
`packages/shader-lib/shaders/` on disk. Assembly produces the same text as
`assembleFragmentShader(id, sources, "desktop330")` in shader-lib, so
everything after the header is byte-identical to the WebGL2 source
(invariant 3).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from inkgraph_cli.errors import ShaderError

GlslType = Literal["float", "int", "vec2", "vec4"]
TextureType = Literal["rgba", "mask"]
KernelOutputType = Literal["rgba", "mask", "display"]
CommonModule = Literal["preamble", "color"]

DESKTOP_HEADER = "#version 330 core\n#define INKGRAPH_DESKTOP 1\n"
VERTEX_FILE = "common/fullscreen.vert.glsl"
REPO_ROOT_ENV = "INKGRAPH_REPO_ROOT"

# Shared modules in assembly order.
COMMON_MODULES: tuple[tuple[CommonModule, str], ...] = (
    ("preamble", "common/preamble.glsl"),
    ("color", "common/color.glsl"),
)


@dataclass(frozen=True, slots=True)
class UniformMeta:
    name: str
    type: GlslType
    array_length: int | None = None


@dataclass(frozen=True, slots=True)
class TextureInputMeta:
    port: str
    sampler: str
    type: TextureType


@dataclass(frozen=True, slots=True)
class ResourceInputMeta:
    resource: str
    sampler: str
    encoding: Literal["srgb8-straight"] = "srgb8-straight"


@dataclass(frozen=True, slots=True)
class KernelMeta:
    """What the executor needs to run a kernel. Tuples are sorted by name, as in the manifest."""

    id: str
    includes: tuple[CommonModule, ...]
    output_type: KernelOutputType
    inputs: tuple[TextureInputMeta, ...] = ()
    resources: tuple[ResourceInputMeta, ...] = ()
    uniforms: tuple[UniformMeta, ...] = ()
    iterations_uniform: str | None = None

    @property
    def file(self) -> str:
        return f"kernels/{self.id}.glsl"

    @property
    def ping_pong(self) -> bool:
        return self.iterations_uniform is not None


RUNTIME_UNIFORMS: tuple[UniformMeta, ...] = (
    UniformMeta("u_canvasSize", "vec2"),
    UniformMeta("u_tileOrigin", "vec2"),
    UniformMeta("u_tileSize", "vec2"),
)


def _tex(port: str, type_: TextureType) -> TextureInputMeta:
    return TextureInputMeta(port, f"u_{port}", type_)


_INK_UNIFORMS = (
    UniformMeta("u_inkIndex", "int"),
    UniformMeta("u_palette", "vec4", 8),
    UniformMeta("u_paletteCount", "int"),
)

KERNELS: dict[str, KernelMeta] = {
    k.id: k
    for k in (
        KernelMeta(
            id="am_halftone@1",
            includes=("preamble",),
            inputs=(_tex("in", "mask"),),
            uniforms=(
                UniformMeta("u_angleDeg", "float"),
                UniformMeta("u_dpi", "float"),
                UniformMeta("u_lpi", "float"),
            ),
            output_type="mask",
        ),
        KernelMeta(
            id="dot_gain@1",
            includes=("preamble",),
            inputs=(_tex("in", "mask"),),
            uniforms=(UniformMeta("u_amount", "float"), UniformMeta("u_iterations", "int")),
            output_type="mask",
            iterations_uniform="u_iterations",
        ),
        KernelMeta(
            id="image_source@1",
            includes=("preamble", "color"),
            resources=(ResourceInputMeta("image", "u_source"),),
            output_type="rgba",
        ),
        KernelMeta(
            id="ink_layer@1",
            includes=("preamble",),
            inputs=(_tex("base", "rgba"), _tex("coverage", "mask")),
            uniforms=_INK_UNIFORMS,
            output_type="rgba",
        ),
        KernelMeta(
            id="mask_to_gray@1",
            includes=("preamble",),
            inputs=(_tex("in", "mask"),),
            output_type="rgba",
        ),
        KernelMeta(
            id="oklab_duotone@1",
            includes=("preamble", "color"),
            inputs=(_tex("image", "rgba"),),
            uniforms=(
                UniformMeta("u_contrast", "float"),
                UniformMeta("u_highlightColor", "vec4"),
                UniformMeta("u_shadowColor", "vec4"),
            ),
            output_type="rgba",
        ),
        KernelMeta(
            id="ordered_dither@1",
            includes=("preamble",),
            inputs=(_tex("in", "mask"),),
            uniforms=(
                UniformMeta("u_levels", "float"),
                UniformMeta("u_matrixSize", "int"),
                UniformMeta("u_spread", "float"),
            ),
            output_type="mask",
        ),
        KernelMeta(
            id="output@1",
            includes=("preamble", "color"),
            inputs=(_tex("in", "rgba"),),
            output_type="display",
        ),
        KernelMeta(
            id="paper_grain_blend@1",
            includes=("preamble", "color"),
            inputs=(_tex("in", "rgba"),),
            uniforms=(
                UniformMeta("u_amount", "float"),
                UniformMeta("u_scale", "float"),
                UniformMeta("u_seed", "int"),
            ),
            output_type="rgba",
        ),
        KernelMeta(
            id="paper_stock@1",
            includes=("preamble",),
            uniforms=(UniformMeta("u_grain", "float"), UniformMeta("u_tone", "vec4")),
            output_type="rgba",
        ),
        KernelMeta(
            id="riso_misregister@1",
            includes=("preamble",),
            inputs=(_tex("in", "mask"),),
            uniforms=(UniformMeta("u_offsetPx", "vec2"),),
            output_type="mask",
        ),
        KernelMeta(
            id="spot_separation@1",
            includes=("preamble", "color"),
            inputs=(_tex("image", "rgba"),),
            uniforms=_INK_UNIFORMS,
            output_type="mask",
        ),
    )
}


def get_kernel(kernel_id: str) -> KernelMeta:
    try:
        return KERNELS[kernel_id]
    except KeyError:
        raise ShaderError(f"unknown kernel {kernel_id!r} (known: {', '.join(KERNELS)})") from None


# ---------------------------------------------------------------------------
# Locating the repository
# ---------------------------------------------------------------------------

_SHADERS_IN_REPO = Path("packages/shader-lib/shaders")


def resolve_repo_root(repo_root: Path | None = None) -> Path:
    """The INKGRAPH checkout: `repo_root`, else `$INKGRAPH_REPO_ROOT`, else the nearest one found
    walking up from this file, then from the working directory."""
    env = os.environ.get(REPO_ROOT_ENV)
    explicit = repo_root if repo_root is not None else Path(env) if env else None
    if explicit is not None:
        if not (explicit / _SHADERS_IN_REPO).is_dir():
            raise ShaderError(f"{explicit} is not an INKGRAPH checkout (no {_SHADERS_IN_REPO}/)")
        return explicit.resolve()
    for start in (Path(__file__).resolve(), Path.cwd() / "_"):
        for parent in start.parents:
            if (parent / _SHADERS_IN_REPO).is_dir():
                return parent
    raise ShaderError(
        f"cannot find {_SHADERS_IN_REPO}/; run inside an INKGRAPH checkout or set {REPO_ROOT_ENV}"
    )


def resolve_shader_root(repo_root: Path | None = None) -> Path:
    """Absolute path of `packages/shader-lib/shaders/`."""
    return resolve_repo_root(repo_root) / _SHADERS_IN_REPO


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _read(shader_root: Path, file: str) -> str:
    # Bytes, not read_text(): universal newlines would silently rewrite a kernel body.
    try:
        return (shader_root / file).read_bytes().decode("utf-8")
    except OSError as error:
        raise ShaderError(f"cannot read shader {shader_root / file}: {error.strerror}") from error


def read_kernel_body(kernel_id: str, shader_root: Path) -> str:
    return _read(shader_root, get_kernel(kernel_id).file)


def assemble_vertex_shader(shader_root: Path) -> str:
    return DESKTOP_HEADER + _read(shader_root, VERTEX_FILE)


def assemble_fragment_shader(kernel_id: str, shader_root: Path) -> str:
    """Desktop header, shared modules in order, then the untouched kernel body."""
    meta = get_kernel(kernel_id)
    parts = [DESKTOP_HEADER]
    for name, file in COMMON_MODULES:
        if name in meta.includes:
            text = _read(shader_root, file)
            parts.append(f"// --- module: {name} ---\n{text}")
            if not text.endswith("\n"):
                parts.append("\n")
    parts.append(f"// --- kernel: {meta.id} ---\n")
    parts.append(read_kernel_body(kernel_id, shader_root))
    return "".join(parts)
