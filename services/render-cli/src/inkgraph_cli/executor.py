"""`HeadlessRenderer`: executes an `inkplan` on a standalone OpenGL 3.3 core context.

Follows the same rules as `packages/gl-runtime/src/renderer.ts`:

- Canvas space has a lower-left origin, so tile row 0 is the bottom row.
- A pass with margin `m` renders the unclipped `S x S` tile grown by `m` on
  every side. Texels outside the canvas are computed but never read
  downstream, because the kernels clamp every read to the canvas.
- A ping-pong pass renders all of its iterations at its input's margin.
- `fullFrame` barrier passes render once at canvas size and are cropped per
  tile for the tiled passes that read them.
- Textures are pooled by `(format, width, height)` and reused as soon as
  their last reader has run (section 5.2).
"""

import os
import struct
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self, cast

import moderngl
import numpy as np
from numpy.typing import NDArray

from inkgraph_cli.errors import GLContextError, RenderError, ShaderError
from inkgraph_cli.plan import (
    BYTES_PER_PIXEL,
    ExecutionPass,
    ExecutionPlan,
    TextureFormat,
    TextureShape,
    UniformValue,
    check_tile_size,
    pass_format,
    ping_pong_iterations,
    releases_after,
    tile_layout,
)
from inkgraph_cli.shaders import (
    DESKTOP_HEADER,
    RUNTIME_UNIFORMS,
    KernelMeta,
    UniformMeta,
    assemble_fragment_shader,
    assemble_vertex_shader,
    get_kernel,
    resolve_shader_root,
)

BACKEND_ENV = "INKGRAPH_GL_BACKEND"
DEFAULT_TILE_SIZE = 256

BitDepth = Literal[8, 16]
Image = NDArray[np.uint8]
"""`(H, W, 4)` RGBA8: sRGB-encoded, straight alpha, top row first."""
Frame = NDArray[np.uint8] | NDArray[np.uint16]

# moderngl (components, dtype). "nu2" is normalized 16-bit; "u2" would be an integer format.
_GL_FORMATS: Mapping[TextureFormat, tuple[int, str]] = {
    "RGBA16F": (4, "f2"),
    "R8": (1, "f1"),
    "RGBA8": (4, "f1"),
    "RGBA16": (4, "nu2"),
}

_GL_DITHER = 0x0BD0

# Runtime utility, not a print kernel: an exact texel copy of a window, zero outside the source.
_CROP_FRAGMENT = (
    DESKTOP_HEADER
    + """
uniform sampler2D u_source;
uniform ivec2 u_origin;
layout(location = 0) out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) + u_origin;
  bool inside = all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, textureSize(u_source, 0)));
  fragColor = inside ? texelFetch(u_source, p, 0) : vec4(0.0);
}
"""
)


# ---------------------------------------------------------------------------
# Uniforms
# ---------------------------------------------------------------------------

_COMPONENTS = {"float": 1, "int": 1, "vec2": 2, "vec4": 4}


def pack_uniform(meta: UniformMeta, value: UniformValue) -> bytes:
    """Encode `value` as the GLSL type the manifest declares. Arrays are zero-padded."""

    def fail(expected: str) -> RenderError:
        return RenderError(f"uniform {meta.name}: expected {expected}, got {value!r}")

    try:
        if meta.array_length is not None:
            if not isinstance(value, tuple) or len(value) > meta.array_length:
                raise fail(f"at most {meta.array_length} {meta.type} rows")
            rows = [pack_uniform(UniformMeta(meta.name, meta.type), row) for row in value]
            return b"".join(rows).ljust(meta.array_length * _COMPONENTS[meta.type] * 4, b"\0")
        if meta.type == "int":
            if not isinstance(value, int | float) or value != int(value):
                raise fail("an integer")
            return struct.pack("=i", int(value))
        if meta.type == "float":
            if not isinstance(value, int | float):
                raise fail("a number")
            return struct.pack("=f", value)
        n = _COMPONENTS[meta.type]
        if not isinstance(value, tuple) or len(value) != n:
            raise fail(f"{n} numbers")
        return struct.pack(f"={n}f", *value)
    except (struct.error, OverflowError) as error:
        raise fail(f"a value that fits {meta.type}") from error


class _Program:
    """A linked program, its empty VAO, and its sampler units."""

    def __init__(
        self, ctx: moderngl.Context, vertex: str, fragment: str, samplers: Sequence[str]
    ) -> None:
        self._program = ctx.program(vertex_shader=vertex, fragment_shader=fragment)
        self._vao = ctx.vertex_array(self._program, [])
        self._units = {name: unit for unit, name in enumerate(samplers)}
        for name, unit in self._units.items():
            self.set(name, struct.pack("=i", unit))

    def set(self, name: str, data: bytes) -> None:
        # `None`: the driver optimized the uniform out. It may also report a shorter array.
        uniform = self._program.get(name, None)
        if isinstance(uniform, moderngl.Uniform):
            uniform.write(data[: uniform.array_length * uniform.dimension * 4])

    def draw(self, target: "Target", textures: Mapping[str, moderngl.Texture]) -> None:
        for name, texture in textures.items():
            texture.use(self._units[name])
        target.framebuffer.use()  # also sets the viewport to the whole target
        self._vao.render(moderngl.TRIANGLES, vertices=3)

    def release(self) -> None:
        self._vao.release()
        self._program.release()


# ---------------------------------------------------------------------------
# Texture pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, slots=True)
class Target:
    """A pooled texture with its permanently attached framebuffer."""

    texture: moderngl.Texture
    framebuffer: moderngl.Framebuffer
    shape: TextureShape


def _configure(texture: moderngl.Texture) -> None:
    texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
    # moderngl maps repeat=False to GL_CLAMP_TO_EDGE.
    texture.repeat_x = False
    texture.repeat_y = False


class TexturePool:
    """Render targets keyed by `(format, width, height)`, reused once released."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self._ctx = ctx
        self._default_framebuffer = ctx.detect_framebuffer(0)
        self._all: list[Target] = []
        self._free: dict[TextureShape, list[Target]] = {}

    @property
    def in_use_count(self) -> int:
        return len(self._all) - sum(map(len, self._free.values()))

    @property
    def allocated_bytes(self) -> int:
        return sum(BYTES_PER_PIXEL[f] * w * h for f, w, h in (t.shape for t in self._all))

    def acquire(self, format_: TextureFormat, width: int, height: int) -> Target:
        shape = (format_, width, height)
        free = self._free.get(shape)
        if free:
            return free.pop()
        components, dtype = _GL_FORMATS[format_]
        texture = self._ctx.texture((width, height), components, dtype=dtype)
        _configure(texture)
        target = Target(texture, self._ctx.framebuffer(color_attachments=[texture]), shape)
        self._all.append(target)
        return target

    def release(self, target: Target) -> None:
        self._free.setdefault(target.shape, []).append(target)

    def trim(self) -> None:
        """Delete every idle texture."""
        idle = {id(t) for free in self._free.values() for t in free}
        self._delete([t for t in self._all if id(t) in idle])
        self._all = [t for t in self._all if id(t) not in idle]
        self._free.clear()

    def close(self) -> None:
        self._delete(self._all)
        self._all.clear()
        self._free.clear()

    def _delete(self, targets: Sequence[Target]) -> None:
        # moderngl re-binds the last used framebuffer after creating another one. If that one
        # has been deleted, core-profile GL raises GL_INVALID_OPERATION, so bind 0 first.
        self._default_framebuffer.use()
        for target in targets:
            target.framebuffer.release()
            target.texture.release()


# ---------------------------------------------------------------------------
# Plan analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Pass:
    data: ExecutionPass
    meta: KernelMeta
    producers: tuple[tuple[str, int], ...]
    """(sampler, producer pass index) for each texture input."""
    uniforms: tuple[tuple[str, bytes], ...]
    iterations: int


@dataclass(frozen=True, slots=True)
class _Region:
    """The canvas rectangle a render target covers. The origin may be negative."""

    x: int
    y: int
    width: int
    height: int


def _analyze(plan: ExecutionPlan) -> tuple[_Pass, ...]:
    """Check the plan against the kernel manifest and encode its uniforms."""
    index_of = {p.node: i for i, p in enumerate(plan.passes)}
    result = []
    for p in plan.passes:
        meta = get_kernel(p.kernel)
        for what, got, expected in (
            ("inputs", p.inputs, [i.port for i in meta.inputs]),
            ("resources", p.resources, [r.resource for r in meta.resources]),
            ("uniforms", p.uniforms, [u.name for u in meta.uniforms]),
        ):
            if sorted(got) != expected:
                raise RenderError(
                    f"pass {p.node}: {what} are [{', '.join(sorted(got))}], "
                    f"but {meta.id} expects [{', '.join(expected)}]"
                )
        result.append(
            _Pass(
                data=p,
                meta=meta,
                producers=tuple((i.sampler, index_of[p.inputs[i.port]]) for i in meta.inputs),
                uniforms=tuple(
                    (u.name, pack_uniform(u, p.uniforms[u.name])) for u in meta.uniforms
                ),
                iterations=ping_pong_iterations(p),
            )
        )
    if result[-1].meta.output_type != "display":
        raise RenderError(f"the last pass must be the OUTPUT node, got {result[-1].meta.id}")
    return tuple(result)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


class HeadlessRenderer:
    """Owns a GL context and every object created in it. Use as a context manager.

    `backend` (or `$INKGRAPH_GL_BACKEND`) selects a glcontext backend; use
    `"egl"` on Linux machines without a display server.
    """

    def __init__(self, *, repo_root: Path | None = None, backend: str | None = None) -> None:
        self._shader_root = resolve_shader_root(repo_root)
        backend = backend or os.environ.get(BACKEND_ENV) or None
        settings: Any = {} if backend is None else {"backend": backend}
        try:
            self._ctx = moderngl.create_standalone_context(require=330, **settings)
        except Exception as error:  # glcontext raises bare Exception, ImportError or ValueError
            raise GLContextError(
                f"cannot create an OpenGL 3.3 core context ({error}); "
                f"on headless Linux set {BACKEND_ENV}=egl"
            ) from error
        self._programs: dict[str, _Program] = {}
        self._crop_program: _Program | None = None
        self._images: dict[str, moderngl.Texture] = {}
        self._analyzed: tuple[ExecutionPlan, tuple[_Pass, ...]] | None = None
        self._closed = False
        with self._ctx:
            self._ctx.enable_only(moderngl.NOTHING)
            self._ctx.disable_direct(_GL_DITHER)
            self._pool = TexturePool(self._ctx)

    # --- Lifecycle ----------------------------------------------------------

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release every GL object and the context. Idempotent."""
        if self._closed:
            return
        self._closed = True
        with self._ctx:
            self._pool.close()
            for texture in self._images.values():
                texture.release()
            self._images.clear()
            for program in self._programs.values():
                program.release()
            self._programs.clear()
            if self._crop_program is not None:
                self._crop_program.release()
                self._crop_program = None
        self._ctx.release()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def device(self) -> str:
        """GL renderer and version strings."""
        return f"{self._ctx.info['GL_RENDERER']} / {self._ctx.info['GL_VERSION']}"

    @property
    def allocated_bytes(self) -> int:
        """GPU bytes of the pooled render targets (source images not included)."""
        return self._pool.allocated_bytes

    @property
    def textures_in_use(self) -> int:
        """Pooled render targets not yet returned; 0 between renders."""
        return self._pool.in_use_count

    @contextmanager
    def _frame(self) -> Iterator[None]:
        """Make the context current, and report GL errors the block caused."""
        if self._closed:
            raise RenderError("the renderer is closed")
        with self._ctx:
            yield
            error = self._ctx.error
            if error != "GL_NO_ERROR":
                raise RenderError(f"OpenGL reported {error} while rendering")

    # --- Public API ---------------------------------------------------------

    def compile_kernel(self, kernel_id: str) -> None:
        """Compile and cache a kernel's program (otherwise done on first draw)."""
        with self._frame():
            self._program(get_kernel(kernel_id))

    def render_full_frame(
        self,
        plan: ExecutionPlan,
        resources: Mapping[str, Image],
        *,
        flip_output: bool = True,
        bit_depth: BitDepth = 8,
    ) -> Frame:
        """Render every pass at canvas size.

        `resources` maps the plan's resource URIs to images. Returns
        `(H, W, 4)` sRGB-encoded, straight-alpha pixels, `uint8` or `uint16`,
        with the top row first. With `flip_output=False` the rows stay
        bottom-up, as OpenGL reads them.
        """
        _check_bit_depth(bit_depth)
        with self._frame():
            passes = self._prepare(plan, resources)
            width, height = plan.canvas.width, plan.canvas.height
            self._check_texture_size(max(width, height), "render tiled instead")
            live: dict[int, Target] = {}
            try:
                self._run_full_frame(plan, passes, range(len(passes)), live, frozenset(), bit_depth)
                frame = self._read(live[len(passes) - 1], width, height, bit_depth)
            finally:
                for target in live.values():
                    self._pool.release(target)
        return _top_row_first(frame) if flip_output else frame

    def render_tiled(
        self,
        plan: ExecutionPlan,
        resources: Mapping[str, Image],
        *,
        tile_size: int = DEFAULT_TILE_SIZE,
        flip_output: bool = True,
        bit_depth: BitDepth = 8,
    ) -> Frame:
        """Render tile by tile with margins. Same pixels as `render_full_frame` (invariant 4)."""
        _check_bit_depth(bit_depth)
        check_tile_size(tile_size)
        layout = tile_layout(plan)
        if not layout.tiled:  # the output itself needs the whole canvas
            return self.render_full_frame(
                plan, resources, flip_output=flip_output, bit_depth=bit_depth
            )
        with self._frame():
            passes = self._prepare(plan, resources)
            width, height = plan.canvas.width, plan.canvas.height
            margin = max([*layout.margins.values(), *layout.crop_margins.values()])
            self._check_texture_size(tile_size + 2 * margin, "use smaller tiles")
            if layout.full_frame:
                self._check_texture_size(max(width, height), "the plan has full-frame passes")

            frame = _new_frame(width, height, bit_depth)
            barriers: dict[int, Target] = {}
            try:
                self._run_full_frame(
                    plan, passes, layout.full_frame, barriers, layout.crop_margins.keys(), bit_depth
                )
                releases = releases_after(plan, layout.tiled)
                for y in range(0, height, tile_size):
                    for x in range(0, width, tile_size):
                        live: dict[int, Target] = {}
                        try:
                            for i in layout.tiled:
                                for _, j in passes[i].producers:
                                    if j in barriers and j not in live:
                                        crop = layout.crop_margins[j]
                                        live[j] = self._crop(barriers[j], x, y, tile_size, crop)
                                m = layout.margins[i]
                                side = tile_size + 2 * m
                                region = _Region(x - m, y - m, side, side)
                                self._execute(plan, passes, i, live, region, bit_depth)
                                for j in releases[i]:
                                    self._pool.release(live.pop(j))
                            # OUTPUT has margin 0, so its target is exactly the tile.
                            w, h = min(tile_size, width - x), min(tile_size, height - y)
                            out = live[len(passes) - 1]
                            frame[y : y + h, x : x + w] = self._read(out, w, h, bit_depth)
                        finally:
                            for target in live.values():
                                self._pool.release(target)
            finally:
                for target in barriers.values():
                    self._pool.release(target)
        return _top_row_first(frame) if flip_output else frame

    # --- Internals ----------------------------------------------------------

    def _prepare(self, plan: ExecutionPlan, resources: Mapping[str, Image]) -> tuple[_Pass, ...]:
        if self._analyzed is None or self._analyzed[0] is not plan:
            self._analyzed = (plan, _analyze(plan))
            self._pool.trim()  # another plan rarely needs the same texture sizes
        self._upload_images(plan.image_uris, resources)
        return self._analyzed[1]

    def _upload_images(self, uris: Sequence[str], resources: Mapping[str, Image]) -> None:
        for uri in [u for u in self._images if u not in uris]:
            self._images.pop(uri).release()
        for uri in uris:
            image = resources.get(uri)
            if image is None:
                raise RenderError(f"no image given for resource {uri!r}")
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4 or not image.size:
                raise RenderError(
                    f"resource {uri!r}: expected an (H, W, 4) uint8 array, "
                    f"got {image.shape} {image.dtype}"
                )
            height, width, _ = image.shape
            self._check_texture_size(max(width, height), f"resource {uri!r} is too large")
            texture = self._images.get(uri)
            if texture is None or texture.size != (width, height):
                if texture is not None:
                    self._images.pop(uri).release()
                texture = self._ctx.texture((width, height), 4, dtype="f1")
                _configure(texture)
                self._images[uri] = texture
            # Raw bytes, top row first: sampleCanvasImage() does the one vertical flip.
            texture.write(np.ascontiguousarray(image))

    def _check_texture_size(self, size: int, hint: str) -> None:
        limit = self._ctx.info["GL_MAX_TEXTURE_SIZE"]
        if size > limit:
            raise RenderError(f"needs a {size} px texture, the GPU allows {limit} ({hint})")

    def _program(self, meta: KernelMeta) -> _Program:
        program = self._programs.get(meta.id)
        if program is None:
            samplers = [i.sampler for i in meta.inputs] + [r.sampler for r in meta.resources]
            program = self._link(
                meta.id, assemble_fragment_shader(meta.id, self._shader_root), samplers
            )
            self._programs[meta.id] = program
        return program

    def _link(self, name: str, fragment: str, samplers: Sequence[str]) -> _Program:
        try:
            return _Program(
                self._ctx, assemble_vertex_shader(self._shader_root), fragment, samplers
            )
        except moderngl.Error as error:
            raise ShaderError(f"{name} does not compile: {error}") from error

    def _run_full_frame(
        self,
        plan: ExecutionPlan,
        passes: Sequence[_Pass],
        group: Sequence[int],
        live: dict[int, Target],
        keep: Collection[int],
        bit_depth: BitDepth,
    ) -> None:
        """Run `group` at canvas size. `live` ends up holding `keep` and every unread output."""
        region = _Region(0, 0, plan.canvas.width, plan.canvas.height)
        releases = releases_after(plan, group)
        for i in group:
            self._execute(plan, passes, i, live, region, bit_depth)
            for j in releases[i]:
                if j not in keep:
                    self._pool.release(live.pop(j))

    def _execute(
        self,
        plan: ExecutionPlan,
        passes: Sequence[_Pass],
        index: int,
        live: dict[int, Target],
        region: _Region,
        bit_depth: BitDepth,
    ) -> None:
        """Run one pass, reading producers from `live` and storing its output there."""
        p = passes[index]
        output = self._pool.acquire(pass_format(p.data, bit_depth), region.width, region.height)
        live[index] = output

        program = self._program(p.meta)
        runtime = (
            (plan.canvas.width, plan.canvas.height),
            (region.x, region.y),
            (region.width, region.height),
        )
        for meta, value in zip(RUNTIME_UNIFORMS, runtime, strict=True):
            program.set(meta.name, pack_uniform(meta, value))
        for name, data in p.uniforms:
            program.set(name, data)

        textures = {sampler: live[j].texture for sampler, j in p.producers}
        for r in p.meta.resources:
            textures[r.sampler] = self._images[p.data.resources[r.resource]]

        if p.iterations == 1:
            program.draw(output, textures)
            return
        # Ping-pong (section 5.3): alternate so that the last write lands in `output`.
        # Consecutive writes differ, so no step ever samples its own target.
        ((sampler, _),) = p.producers
        scratch = self._pool.acquire(*output.shape)
        try:
            for step in range(p.iterations):
                write = output if (p.iterations - 1 - step) % 2 == 0 else scratch
                program.draw(write, textures)
                textures[sampler] = write.texture
        finally:
            self._pool.release(scratch)

    def _crop(self, source: Target, x: int, y: int, tile_size: int, margin: int) -> Target:
        """Copy the tile at (x, y) plus `margin` out of a full-frame barrier texture."""
        if self._crop_program is None:
            self._crop_program = self._link("crop", _CROP_FRAGMENT, ["u_source"])
        side = tile_size + 2 * margin
        target = self._pool.acquire(source.shape[0], side, side)
        self._crop_program.set("u_origin", struct.pack("=2i", x - margin, y - margin))
        self._crop_program.draw(target, {"u_source": source.texture})
        return target

    def _read(self, target: Target, width: int, height: int, bit_depth: BitDepth) -> Frame:
        """Read the lower-left `width x height` texels, bottom row first."""
        frame = _new_frame(width, height, bit_depth)
        target.framebuffer.read_into(
            frame,
            viewport=(0, 0, width, height),
            components=4,
            dtype="f1" if bit_depth == 8 else "nu2",
        )
        return frame


def _new_frame(width: int, height: int, bit_depth: BitDepth) -> Frame:
    if bit_depth == 8:
        return np.empty((height, width, 4), np.uint8)
    return np.empty((height, width, 4), np.uint16)


def _top_row_first(frame: Frame) -> Frame:
    return cast(Frame, np.ascontiguousarray(frame[::-1]))


def _check_bit_depth(bit_depth: int) -> None:
    if bit_depth not in (8, 16):
        raise RenderError(f"bit depth must be 8 or 16, got {bit_depth}")
