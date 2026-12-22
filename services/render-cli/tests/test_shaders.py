import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from helpers import REPO_ROOT, needs_node
from inkgraph_cli.errors import ShaderError
from inkgraph_cli.shaders import (
    COMMON_MODULES,
    DESKTOP_HEADER,
    KERNELS,
    REPO_ROOT_ENV,
    RUNTIME_UNIFORMS,
    VERTEX_FILE,
    UniformMeta,
    assemble_fragment_shader,
    assemble_vertex_shader,
    get_kernel,
    resolve_shader_root,
)

SHADER_LIB = REPO_ROOT / "packages/shader-lib"
SHADERS = resolve_shader_root()

# Dumps shader-lib's own manifest and assembler output for both targets.
DUMP_SCRIPT = """
const lib = await import(process.argv[1]);
const { loadAllShaderSources, readShaderText } = await import(process.argv[2]);
const sources = loadAllShaderSources();
const vertex = readShaderText(lib.FULLSCREEN_VERTEX_FILE);
const targets = (f) => ({ webgl2: f("webgl2"), desktop330: f("desktop330") });
process.stdout.write(JSON.stringify({
  manifest: lib.KERNEL_MANIFEST,
  runtime: lib.RUNTIME_UNIFORMS,
  modules: lib.COMMON_MODULES.map((m) => [m.name, m.file]),
  vertex: targets((t) => lib.assembleVertexShader(vertex, t)),
  fragments: Object.fromEntries(lib.KERNEL_MANIFEST.map((k) =>
    [k.id, targets((t) => lib.assembleFragmentShader(k.id, sources, t).source)])),
}));
"""


@pytest.fixture(scope="module")
def shader_lib() -> dict[str, Any]:
    urls = [(SHADER_LIB / "dist" / name).as_uri() for name in ("index.js", "node.js")]
    result = subprocess.run(
        ["node", "--input-type=module", "-e", DUMP_SCRIPT, *urls],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    data: dict[str, Any] = json.loads(result.stdout)
    return data


def _uniform_json(u: UniformMeta) -> dict[str, Any]:
    data: dict[str, Any] = {"name": u.name, "type": u.type}
    return data if u.array_length is None else data | {"arrayLength": u.array_length}


def test_kernel_ids_match_manifest_ts() -> None:
    """Reads the TypeScript source, so it runs without Node and cannot see a stale dist/."""
    source = (SHADER_LIB / "src/manifest.ts").read_text()
    specs = source[
        source.index("const KERNEL_SPECS") : source.index("export const KERNEL_MANIFEST")
    ]
    ids = [f"{n}@{v}" for n, v in re.findall(r'\bname: "(\w+)",\s*version: (\d+),', specs)]
    assert len(ids) == 12
    assert sorted(ids) == list(KERNELS)


def test_kernel_files_on_disk_match_the_registry() -> None:
    on_disk = sorted(
        p.relative_to(SHADERS).as_posix() for p in (SHADERS / "kernels").glob("*.glsl")
    )
    assert on_disk == sorted(k.file for k in KERNELS.values())


@needs_node
def test_metadata_matches_the_manifest(shader_lib: dict[str, Any]) -> None:
    ours = [
        {
            "id": k.id,
            "file": k.file,
            "includes": list(k.includes),
            "inputs": [{"port": i.port, "sampler": i.sampler, "type": i.type} for i in k.inputs],
            "resources": [
                {"resource": r.resource, "sampler": r.sampler, "encoding": r.encoding}
                for r in k.resources
            ],
            "uniforms": [_uniform_json(u) for u in k.uniforms],
            "outputType": k.output_type,
            "pingPong": k.ping_pong,
            "iterationsUniform": k.iterations_uniform,
        }
        for k in KERNELS.values()
    ]
    theirs = [{f: k.get(f) for f in ours[0]} for k in shader_lib["manifest"]]
    assert ours == theirs
    assert [_uniform_json(u) for u in RUNTIME_UNIFORMS] == shader_lib["runtime"]
    assert [list(m) for m in COMMON_MODULES] == shader_lib["modules"]


@needs_node
def test_assembly_matches_shader_lib(shader_lib: dict[str, Any]) -> None:
    webgl_header = "#version 300 es\n"
    assert assemble_vertex_shader(SHADERS) == shader_lib["vertex"]["desktop330"]
    for kernel_id, sources in shader_lib["fragments"].items():
        desktop = assemble_fragment_shader(kernel_id, SHADERS)
        assert desktop == sources["desktop330"]
        # Past the header, the browser and the CLI compile the same bytes.
        assert desktop.removeprefix(DESKTOP_HEADER) == sources["webgl2"].removeprefix(webgl_header)


@pytest.mark.parametrize("kernel_id", KERNELS)
def test_kernel_body_is_byte_identical(kernel_id: str) -> None:
    source = assemble_fragment_shader(kernel_id, SHADERS).encode()
    body = (SHADERS / get_kernel(kernel_id).file).read_bytes()
    assert source.endswith(f"// --- kernel: {kernel_id} ---\n".encode() + body)
    assert source.startswith(DESKTOP_HEADER.encode())
    assert source.count(b"#version") == 1


def test_no_trigonometric_hashing() -> None:
    for file in SHADERS.rglob("*.glsl"):
        code = re.sub(r"//.*|\s", "", file.read_text())
        assert "fract(sin(" not in code, file


def test_line_endings_survive_assembly(tmp_path: Path) -> None:
    for file in [VERTEX_FILE, *(f for _, f in COMMON_MODULES), *(k.file for k in KERNELS.values())]:
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_bytes(b"void f() {}\r\n// no newline at the end")
    source = assemble_fragment_shader("output@1", tmp_path)
    assert source.count("void f() {}\r\n") == 3
    assert "at the end\n// --- module: color" in source


def test_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ShaderError, match="unknown kernel 'blur@1'"):
        get_kernel("blur@1")
    with pytest.raises(ShaderError, match="cannot read shader"):
        assemble_vertex_shader(tmp_path)
    with pytest.raises(ShaderError, match="not an INKGRAPH checkout"):
        resolve_shader_root(tmp_path)
    monkeypatch.setenv(REPO_ROOT_ENV, str(tmp_path))
    with pytest.raises(ShaderError, match="not an INKGRAPH checkout"):
        resolve_shader_root()
