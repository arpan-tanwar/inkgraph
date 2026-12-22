# INKGRAPH

[![CI](https://github.com/arpan-tanwar/inkgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/arpan-tanwar/inkgraph/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-111111)](LICENSE)
![Node 22.12+](https://img.shields.io/badge/node-%3E%3D22.12-1E40FF)
![Python 3.12+](https://img.shields.io/badge/python-%3E%3D3.12-1E40FF)

**Node-based procedural shader & print-FX graph compiler.**

INKGRAPH compiles a graph of print-process nodes (halftone screens, Risograph
misregistration, ink bleed, paper grain, spot-color separation) into an
ordered, type-checked GPU execution plan. One graph file, `*.inkgraph.json`,
drives two front-ends that run the **same GLSL ES 3.00 kernels**:

- **`apps/studio`**: an interactive WebGL2 editor that renders through tiled
  framebuffer objects (FBOs) with an LRU tile cache, so editing one node
  re-renders only the tiles that changed.
- **`services/render-cli`**: a headless Python renderer built on
  `moderngl` that pipes raw frames into `ffmpeg` for batch stills and video,
  and checks output against golden images with SSIM and PSNR.

Both front-ends render the same picture: the two runtimes agree at 78.80 dB PSNR
or better on an Apple M2 ([benchmarks](#measured-benchmarks-apple-m2)).

> **`v0.1.0`** ships the full path from graph to print:
>
> - a **graph compiler** with typed ports, cycle reports that name the wires,
>   and content keys for incremental rendering
> - **12 print-FX kernels** shared by both runtimes
> - a **WebGL2 runtime** with tiled rendering, texture reuse and an LRU tile cache
> - the **studio**, with a patchbay node editor and a live darkroom viewport
> - a **headless CLI** for 8- and 16-bit PNG stills and `ffmpeg` video with exact
>   frame rates and BT.709 color tags
> - a **golden-image harness** (PSNR ≥ 40 dB, SSIM ≥ 0.995) that also requires
>   tiled and full-frame renders to be identical
>
> 771 tests cover it: 580 Vitest and 191 pytest.
> Next: **[ROADMAP.md](ROADMAP.md)**.

---

## Architecture

```mermaid
flowchart LR
    IR["Graph IR (.inkgraph.json)"]

    subgraph CORE["packages/graph-core (TypeScript)"]
        PARSE["Parse and validate schema"]
        TYPES["Port type check (rgba, mask, scalar, vec2, palette)"]
        TOPO["Kahn topological sort and cycle report"]
        PRUNE["Prune nodes unreachable from OUTPUT"]
        DIRTY["Dirty-generation hashing and tile margin bleed"]
        PLAN["Execution plan (ordered passes)"]
        PARSE --> TYPES --> TOPO --> PRUNE --> DIRTY --> PLAN
    end

    LIB["packages/shader-lib (GLSL ES 3.00 kernels)"]

    subgraph WEB["Browser"]
        RT["packages/gl-runtime (WebGL2: texStorage2D, FBO aliasing, ping-pong, LRU tiles)"]
        STUDIO["apps/studio (RISO-HW editor)"]
        RT --> STUDIO
    end

    subgraph HEADLESS["Render box"]
        CLI["services/render-cli (Python 3.12 + moderngl)"]
        FF["ffmpeg (rawvideo pipe)"]
        GOLD["Golden-image harness (SSIM / PSNR)"]
        CLI --> FF
        CLI --> GOLD
    end

    IR --> PARSE
    PLAN --> RT
    PLAN -- "plan as JSON" --> CLI
    LIB --> RT
    LIB --> CLI
```

The compiler lives in one place. `graph-core` turns the IR into a plan: an
ordered list of passes, each with its kernel id, input bindings, uniforms and
output size. Neither runtime ever sees a cyclic or badly typed graph. The two
runtimes only execute plans, and both load their kernels from `shader-lib`, so
the GPU programs that ship in the browser are the ones the golden-image tests
check.

Full specification: **[docs/architecture.md](docs/architecture.md)**.

---

## Design language: RISO-HW // POCKET PRESS

The studio UI looks like a piece of print-shop hardware: a pocket-sized press
with a paper bed, ink drums and labelled switches. It does not look like a
glassy SaaS dashboard.

| Element | Token | Rule |
| --- | --- | --- |
| Canvas | `#F3EFE6` archival paper | The whole app sits on uncoated stock. No pure white surfaces. |
| Ink | `#111111` | Every panel, node and control has a **2px solid ink border**. |
| Depth | Offset hard shadow | `4px 4px 0 #111111`. No blur, no soft elevation. Pressed controls drop the offset to `0 0`. |
| Spot: Red | `#FF3B1D` | Primary action, selection, error state. |
| Spot: Blue | `#1E40FF` | Wires, links, focus rings. |
| Spot: Fluoro | `#B8FF00` | Live/dirty indicators, "on press" status. Used sparingly. |

**Nodes are named after real print techniques**, not moods. A node is
`AM Halftone (45°, 85 lpi)`, `Riso Misregister`, `Dot Gain`,
`Spot Separation` or `Paper Grain`, never `Vintage Vibes` or `Dreamy Glow`.
The name says what the operation does physically, so a user who knows print
can predict the output, and anyone else can look the term up.

Each spot color carries one meaning. Wires are always blue and errors are
always red, so color conveys state and is not decoration.

---

## Workspace layout

| Path | Language | Role |
| --- | --- | --- |
| `packages/graph-core` | TypeScript | IR schema, port types, DAG compiler (Kahn sort, cycle paths, pruning), dirty hashing, tile margin math. No GPU or DOM dependency. |
| `packages/shader-lib` | GLSL ES 3.00 + TS | Kernel sources and their metadata: ports, uniforms, sampling radius `r_node`. Shared byte for byte by both runtimes. |
| `packages/gl-runtime` | TypeScript | WebGL2 executor: immutable `texStorage2D` textures, FBO pool with lifetime aliasing, ping-pong passes, LRU tile cache. |
| `apps/studio` | TypeScript (Vite) | Node editor and preview viewport in the RISO-HW design language. |
| `services/render-cli` | Python 3.12 | Headless `moderngl` executor, `ffmpeg` raw-frame pipe, SSIM/PSNR golden-image harness. |

Root configuration:

| File | Purpose |
| --- | --- |
| `package.json` | npm workspaces (`packages/*`, `apps/*`) and fan-out scripts |
| `tsconfig.base.json` | Strict compiler baseline that every TS package extends |
| `.github/workflows/ci.yml` | CI: build, typecheck, lint and test on every push to `main` and every pull request |
| `.editorconfig` | UTF-8, LF, 2-space TS/JSON/YAML/MD, 4-space Python |

`services/render-cli` is not an npm workspace on purpose. It is a Python
project with its own virtual environment and reads the kernels from
`packages/shader-lib` on disk.

---

## Quickstart

Requirements: **Node 22.12+** with **npm** (the repo uses npm workspaces, not
pnpm or yarn). `services/render-cli` also needs **Python 3.12+** with
**[uv](https://docs.astral.sh/uv/)**, an OpenGL 3.3 driver, and **ffmpeg** for
video and 16-bit stills.

```sh
npm install         # installs all workspaces
npm test            # runs each workspace's test script
npm run typecheck   # tsc --noEmit in every TS workspace
npm run build --workspaces --if-present

cd services/render-cli
uv run pytest       # creates the virtual environment on first use
uv run inkgraph render-image tests/fixtures/two-color-riso.inkplan.json -i photo.png -o out.png
uv run inkgraph render-video tests/fixtures/two-color-riso.inkplan.json -i clip.mp4 -o out.mp4
```

To open the studio, run `npm run dev --workspace=@inkgraph/studio` and visit the
address Vite prints (port 5173 by default). It needs a browser with WebGL2.

### Checks

| Command | What it covers |
| --- | --- |
| `npm test` | 580 Vitest tests: 240 in `graph-core`, 24 in `shader-lib`, 91 in `gl-runtime` (against a recording WebGL2 mock) and 225 in `studio`. |
| `npm run typecheck` | `tsc --noEmit` over the sources and tests of all four workspaces. |
| `npm run build --workspaces --if-present` | `dist/` for the three packages and a production Vite bundle of the studio. |
| `uv run pytest` | 191 tests: plans, shader assembly, executor, metrics, end-to-end video, CLI and golden images. |
| `uv run ruff check src tests` | Python lint. |
| `uv run mypy src tests` | Python types, in `--strict` mode. |

The `uv` commands run in `services/render-cli`. Python tests that need a GL
context, `ffmpeg`, or Node with built packages are skipped when those are
missing. Set `INKGRAPH_REQUIRE_GL=1` to turn a missing GL context into an error.

CI runs all of these on Linux without a GPU. There, 131 of the 191 Python tests
run and the 60 that need a GL context are skipped, so **run `uv run pytest` on a
machine with a GPU before changing a kernel or the executor**.

After an intended change to the rendered output, regenerate the golden PNGs
with `uv run pytest tests/test_golden.py --update-golden` in
`services/render-cli` and review the image diff like code.

---

## Measured benchmarks (Apple M2)

`services/render-cli`, `two-color-riso` plan (10 passes) at 2048×2048, 8-bit
output, including readback to numpy:

| Mode | Time per frame | Render-target memory |
| --- | --- | --- |
| Full-frame | ~12 ms | 92.00 MiB |
| Tiled, 256 px | ~77 ms | 2.08 MiB |

The same plans in both runtimes, `moderngl` against `gl-runtime` (WebGL2 in
Chrome, ANGLE on Metal):

| Plans | PSNR | SSIM |
| --- | --- | --- |
| `two-color-riso` at 2048×2048 | 78.80 dB | 1.000000 |
| `riso-dot-gain-1`, `-2`, `-3` at 700×500 | 84.24 to 85.31 dB | 1.000000 |
| OKLab duotone + paper grain at 700×500 | 108.34 dB | 1.000000 |
| Separation + ordered dither, passthrough at 700×500 | identical | 1.000000 |

Sources: times are single runs made while building `v0.1.0`. The tiled one
includes allocating its textures; repeated tiled frames had medians of 56 to
70 ms, full-frame ones 11 to 16 ms. Memory is what
`uv run inkgraph inspect tests/fixtures/two-color-riso.inkplan.json` reports,
and the tests check that estimate against the real allocation. The
cross-runtime comparison was run by hand and is not in the test suite.

---

## Known limitations

- **Software GPUs are not tile-exact.** On an Apple M2, tiled and full-frame
  renders are identical. On SwiftShader, Chrome's software renderer, 0.57% of
  pixels differed in our comparison (16,916 of 2,968,000), because its `LINEAR`
  texture filter is not exact at pixel centers. The measurements and the fix are
  in [Milestone 6](ROADMAP.md#6-software-gpu-exactness-and-gl-tests-in-ci).
- **CI does not render.** GitHub's standard runners have no GPU, so the golden
  images and end-to-end video tests are checked on a developer machine.
- **One GPU measured.** All benchmark numbers come from a single Apple M2.
- **Video output has no audio track.**

---

## Completed foundation (`v0.1.0`)

| Package | What is done |
| --- | --- |
| `graph-core` | IR schema, port type checking, Kahn sort with cycle paths, pruning, content keys, dirty tracking, tile margins |
| `shader-lib` | 12 GLSL kernels, kernel manifest, one source assembled for WebGL2 and desktop OpenGL 3.3 |
| `gl-runtime` | WebGL2 executor, texture aliasing, ping-pong passes, LRU tile cache, context-loss recovery |
| `studio` | Patchbay editor with undo and bypass, darkroom viewport, OKLab pixel probe, PNG and graph export |
| `render-cli` | `moderngl` executor, stills and video, plan inspection, PSNR/SSIM golden images |

**What's next: [ROADMAP.md](ROADMAP.md)** covers error diffusion on WebGPU, a Rust
and WebAssembly compiler core, subgraph macros, audio-reactive renders, an MCP
server, and GPU tests in CI.

---

## License

[MIT](LICENSE) © 2026 Arpan Tanwar
