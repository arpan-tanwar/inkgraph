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

> **Status: Day 3.** `packages/gl-runtime` now executes plans on WebGL2:
> `ProgramCache` compiles every kernel against one shared fullscreen-triangle
> vertex shader and uploads uniforms with their manifest GLSL types, and
> `InkGraphRenderer` runs a plan full-frame (with linear-scan FBO aliasing) or
> one 256 px tile at a time, with margin-padded tiles, ping-pong `dot_gain`,
> cropped `fullFrame` barriers, the byte-budgeted LRU tile cache, raw sRGB
> image uploads and context-loss recovery. In headless Chrome on a real GPU
> (ANGLE Metal), tiled and full-frame renders of `two-color-riso` and
> `dot_gain` match pixel for pixel, edge tiles included. Days 1 and 2 shipped
> `graph-core` (IR, DAG compiler, content keys, tile margins) and
> `shader-lib` (12 GLSL ES 3.00 kernels, manifest, dual-target assembler).
> The [roadmap](#roadmap) says when the remaining pieces land.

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
pnpm or yarn). Python 3.12 is only needed for `services/render-cli` from Day 6.

```sh
npm install         # installs all workspaces
npm test            # runs each workspace's test script
npm run typecheck   # tsc --noEmit in every TS workspace
npm run lint        # lint every workspace
```

| Command | Day 3 status |
| --- | --- |
| `npm install` | Works. Installs `packages/graph-core` (`zod`), `packages/shader-lib` (zero runtime dependencies) and `packages/gl-runtime` (depends only on the two workspace packages), plus shared dev tools (`typescript`, `vitest`). |
| `npm test` | Passes. Runs 355 Vitest tests: 240 in `graph-core` (schema, registry, compiler, content keys, `DirtyTracker`, tile margins), 24 in `shader-lib` (manifest, validator, byte-identical dual-target assembly) and 91 in `gl-runtime` (liveness, FBO pool and aliasing, LRU tile cache, ping-pong, `ProgramCache`, `InkGraphRenderer` against a recording WebGL2 mock). |
| `npm run typecheck` | Passes. Runs `tsc --noEmit` across `graph-core` (main, test), `shader-lib` (main, browser-only, test) and `gl-runtime` (main, test). |
| `npm run lint` | No-op for now. No workspace defines a `lint` script yet. |

Root scripts pass `--workspaces --if-present`, so a package that doesn't
define a script is skipped rather than failing the run.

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
