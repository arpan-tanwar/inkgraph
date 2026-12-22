# INKGRAPH

**Node-based procedural shader & print-FX graph compiler.**

INKGRAPH compiles a graph of print-process nodes (halftone screens, Risograph
misregistration, ink bleed, paper grain, spot-color separation) into an
ordered, type-checked GPU execution plan. One graph file, `*.inkgraph.json`,
drives two front-ends that run the **same GLSL ES 3.00 kernels**:

- **`apps/studio`**: an interactive WebGL2 editor that renders through tiled
  framebuffer objects (FBOs) with an LRU tile cache, so editing one node
  re-renders only the tiles that changed.
- **`services/render-cli`**: a headless Python 3.12 renderer built on
  `moderngl` that pipes raw frames into `ffmpeg` for batch stills and video,
  and checks output against golden images with SSIM and PSNR.

Same graph in, same pixels out, in the browser or on a render box.

> **Status: Day 6.** `services/render-cli` runs compiled plans without a
> browser. It executes the same `shader-lib` kernels on a headless `moderngl`
> context, full-frame or tiled with margin bleed, and matches the WebGL2
> runtime at 78.80 dB PSNR or better on an Apple M2
> ([benchmarks](#measured-benchmarks-apple-m2)). The `inkgraph` command
> inspects plans, renders 8- and 16-bit PNG stills, and streams video through
> `ffmpeg` over raw pipes with no intermediate frame files, exact rational
> frame rates and BT.709 color tags. A **golden-image harness** compares every
> fixture with a committed PNG (PSNR >= 40 dB, SSIM >= 0.995) and requires the
> tiled and full-frame renders to be identical. Day 5 shipped the studio's
> **Patchbay** node editor, Day 4 the WebGL2 **Darkroom Viewport**, the
> **Telemetry Bar** and the **Quick Patch Deck**; Days 1 to 3 shipped
> `graph-core`, `shader-lib` and `gl-runtime`. This completes the
> [roadmap](#roadmap).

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

| Path | Language | Role | Lands |
| --- | --- | --- | --- |
| `packages/graph-core` | TypeScript | IR schema, port types, DAG compiler (Kahn sort, cycle paths, pruning), dirty hashing, tile margin math. No GPU or DOM dependency. | Day 1 to 2 |
| `packages/shader-lib` | GLSL ES 3.00 + TS | Kernel sources and their metadata: ports, uniforms, sampling radius `r_node`. Shared byte for byte by both runtimes. | Day 2 to 3 |
| `packages/gl-runtime` | TypeScript | WebGL2 executor: immutable `texStorage2D` textures, FBO pool with lifetime aliasing, ping-pong passes, LRU tile cache. | Day 3 |
| `apps/studio` | TypeScript (Vite) | Node editor and preview viewport in the RISO-HW design language. | Day 4 to 5 |
| `services/render-cli` | Python 3.12 | Headless `moderngl` executor, `ffmpeg` raw-frame pipe, SSIM/PSNR golden-image harness. | Day 6 |

Root configuration:

| File | Purpose |
| --- | --- |
| `package.json` | npm workspaces (`packages/*`, `apps/*`) and fan-out scripts |
| `tsconfig.base.json` | Strict compiler baseline that every TS package extends |
| `.editorconfig` | UTF-8, LF, 2-space TS/JSON/YAML/MD, 4-space Python |

`services/render-cli` is not an npm workspace on purpose. It is a Python
project with its own virtual environment and reads the kernels from
`packages/shader-lib` on disk.

---

## Quickstart

Requirements: **Node 22+** with **npm** (the repo uses npm workspaces, not
pnpm or yarn). `services/render-cli` also needs **Python 3.12** with
**[uv](https://docs.astral.sh/uv/)**, an OpenGL 3.3 driver, and **ffmpeg** for
video and 16-bit stills.

```sh
npm install         # installs all workspaces
npm test            # runs each workspace's test script
npm run typecheck   # tsc --noEmit in every TS workspace
npm run lint        # lint every workspace
npm run build --workspaces --if-present

cd services/render-cli
uv run pytest       # creates the virtual environment on first use
uv run inkgraph render-image tests/fixtures/two-color-riso.inkplan.json -i photo.png -o out.png
uv run inkgraph render-video tests/fixtures/two-color-riso.inkplan.json -i clip.mp4 -o out.mp4
```

| Command | Day 6 status |
| --- | --- |
| `npm install` | Works. Installs `packages/graph-core` (`zod`), `packages/shader-lib` (zero runtime dependencies), `packages/gl-runtime` (depends only on the two workspace packages) and `apps/studio` (`react`, `react-dom` and the three workspace packages; Vite and `@vitejs/plugin-react` as dev tools), plus shared dev tools (`typescript`, `vitest`). |
| `npm test` | Passes. Runs 580 Vitest tests: 240 in `graph-core` (schema, registry, compiler, content keys, `DirtyTracker`, tile margins), 24 in `shader-lib` (manifest, validator, byte-identical dual-target assembly), 91 in `gl-runtime` (liveness, FBO pool and aliasing, LRU tile cache, ping-pong, `ProgramCache`, `InkGraphRenderer` against a recording WebGL2 mock) and 225 in `studio` (OKLab probe math, presets and control updates, sample plates, shader parity, PNG row flip and graph JSON export, image sources, undo history with coalescing, graph editing and bypass splicing, auto-layout, foley, control math, patchbay view transforms and cable facts). |
| `npm run typecheck` | Passes. Runs `tsc --noEmit` across `graph-core` (main, test), `shader-lib` (main, browser-only, test), `gl-runtime` (main, test) and `studio` (app, test). |
| `npm run build --workspaces --if-present` | Passes. Emits `dist/` for the three packages and a production Vite bundle of the studio in `apps/studio/dist/`. |
| `npm run dev --workspace=@inkgraph/studio` | Starts the studio on Vite's dev server (port 5173, or the next free port). Needs a browser with WebGL2. |
| `npm run lint` | No-op for now. No workspace defines a `lint` script yet. |
| `cd services/render-cli && uv run pytest` | Passes. Runs 191 tests: plan parsing and compilation, shader assembly, executor, metrics, `ffmpeg` commands and end-to-end video, CLI, and 29 in the golden-image harness. Tests that need a GL context, `ffmpeg`, or Node with built packages are skipped without them; `INKGRAPH_REQUIRE_GL=1` turns a missing GL context into an error. |
| `cd services/render-cli && uv run ruff check src tests` | Passes. |
| `cd services/render-cli && uv run mypy src tests` | Passes in `--strict` mode (set in `pyproject.toml`). |

Root scripts pass `--workspaces --if-present`, so a package that doesn't
define a script is skipped rather than failing the run.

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

Sources: times are single runs made while building Day 6. The tiled one
includes allocating its textures; repeated tiled frames had medians of 56 to
70 ms, full-frame ones 11 to 16 ms. Memory is what
`uv run inkgraph inspect tests/fixtures/two-color-riso.inkplan.json` reports,
and the tests check that estimate against the real allocation. The
cross-runtime comparison was run by hand and is not in the test suite.

---

## Roadmap

| Day | Milestone |
| --- | --- |
| 1 | Monorepo bootstrap, architecture spec. `graph-core`: IR types, port type checking, Kahn sort with cycle-path reporting, reachability pruning from `OUTPUT`. |
| 2 | Dirty-generation hashing, tile margin-bleed propagation. First `shader-lib` kernels. |
| 3 | `gl-runtime`: WebGL2 executor, FBO aliasing, ping-pong, LRU tile cache. |
| 4 to 5 | `apps/studio`: node editor and viewport in RISO-HW // POCKET PRESS. |
| 6 | `services/render-cli`: `moderngl` and `ffmpeg` pipeline, SSIM/PSNR golden images. |

---

## License

[MIT](LICENSE) © 2026 Arpan Tanwar
