# INKGRAPH roadmap

What comes after `v0.1.0`. None of this is built yet. Each milestone lists its
design, the invariants it must keep, how we know it is finished, and what could
go wrong. Section numbers refer to
[docs/architecture.md](docs/architecture.md).

| # | Milestone | Main packages | Depends on |
| --- | --- | --- | --- |
| [1](#1-webgpu-compute-backend-for-error-diffusion) | WebGPU compute backend for error diffusion | `shader-lib`, new `gpu-runtime`, `render-cli` | |
| [2](#2-rust-and-webassembly-compiler-core) | Rust and WebAssembly compiler core | new `graph-core-rs` | |
| [3](#3-subgraph-macros-and-bounded-feedback) | Subgraph macros and bounded feedback | `graph-core`, both runtimes | |
| [4](#4-audio-reactive-uniforms) | Audio-reactive uniforms | `graph-core`, `render-cli`, `studio` | |
| [5](#5-mcp-server-and-hot-reload-watcher) | MCP server and hot-reload watcher | new `services/mcp` | |
| [6](#6-software-gpu-exactness-and-gl-tests-in-ci) | Software-GPU exactness and GL tests in CI | `shader-lib`, `render-cli`, CI | |

The numbers are labels, not an order. **Milestone 6 should go first**: it is the
smallest, and until it lands CI cannot run a single test that draws pixels, so
every other milestone would rely on someone running the GPU tests by hand.

Rules for all of them:

- The five design invariants hold. A milestone that needs an exception says so
  below and changes the architecture document in the same pull request.
- A kernel whose output changes gets a new version (`name@2`). The kernel id is
  part of the content key, so old cache entries and old plans stay correct.
- Golden images change only through `--update-golden`, with the image diff
  reviewed like code.

---

## 1. WebGPU compute backend for error diffusion

**Goal.** Floyd-Steinberg and Atkinson dithering as graph nodes. Both push each
pixel's quantization error into pixels that have not been processed yet. A
WebGL2 fragment shader cannot do that, because all its pixels run independently.
This is why `v0.1.0` ships only ordered (Bayer) dithering.

**Design**

- *Diagonal wavefronts.* In both filters, pixel `(x, y)` depends only on pixels
  with a smaller `x + 2y`. All pixels with the same `x + 2y` can therefore run
  in parallel. A `W × H` canvas takes `W + 2(H − 1)` dispatches, each covering at
  most `min(H, ⌈W / 2⌉)` pixels. At 2048 × 2048 that is 6,142 dispatches of up
  to 1,024 pixels.
- *Integer error.* Errors accumulate in `i32` fixed point in a storage buffer,
  with the filter weights over 16 (Floyd-Steinberg) or 8 (Atkinson). Integer
  sums do not depend on the vendor's float rounding.
- *Plan.* The nodes declare `radius: Infinity`, because error can travel across
  the whole canvas. The planner already handles this as a full-frame barrier
  (4.2). The kernel manifest gains a `stage` field (`fragment` or `compute`).
- *Reference.* A plain serial implementation defines the correct output. The
  WGSL kernel is tested against it.

**Invariants.** Invariant 3 (one copy of each kernel) needs a written exception:
the WGSL kernel and the serial reference are two implementations, kept equal by
a test instead of by shared source. Invariant 4 holds through the full-frame
barrier.

**Done when**

- WGSL output is byte-identical to the serial reference on random, gradient and
  1-pixel-wide inputs, for both filters.
- Every existing WebGL2 plan renders as before, with its golden image unchanged.
- Without WebGPU, the studio names the unsupported node and does not silently
  substitute another dither.

**Risks and trade-offs**

- *Dispatch overhead.* Thousands of small dispatches may cost more than the
  arithmetic. Measure before optimizing; the fallback is processing blocks of
  pixels per wavefront.
- *Crossing APIs.* WebGL2 and WebGPU cannot share a texture, so a mixed plan
  pays for a copy at each boundary. Porting all kernels to WGSL avoids the copy
  but breaks invariant 3 for every kernel.
- *Headless rendering.* `render-cli` targets OpenGL 3.3, which has no compute
  shaders, and macOS stops at OpenGL 4.1, which has none either. Its options are
  the serial reference on the CPU or a second backend on `wgpu`. Start with the
  CPU.

---

## 2. Rust and WebAssembly compiler core

**Goal.** One compiled core that the studio loads as WebAssembly and
`render-cli` can call without starting Node.

**Design**

- A Rust crate with the compiler stages from section 3 (validation, type check,
  Kahn sort, Tarjan cycle report, pruning), margin propagation and content keys,
  built with `wasm-pack`.
- *Hashing.* FNV-1a 64 stays the default, so keys match today's. xxHash64 would
  change every key; if profiling justifies it, it ships behind a new key version.
- *Color.* The OKLab conversions that now live in the studio's `color-probe.ts`,
  plus a baker for 3D lookup tables, which is new. Tables are written to Wasm
  memory and exposed as a typed-array view, so uploading one to the GPU needs no
  copy on the JavaScript side.
- The TypeScript compiler stays as the reference until the fuzz tests have been
  clean for a full release.

**Invariants.** Invariant 1 (same IR bytes, same plan bytes) now spans two
languages. Invariant 2 is at risk while two compilers exist, so only one is
active in a given build.

**Done when**

- A fuzzer that generates valid and invalid graphs finds no difference between
  the two compilers in plan bytes, content keys or diagnostics.
- All 240 `graph-core` tests pass against the Wasm build.
- A benchmark of both compilers on small and large graphs is published,
  including Wasm start-up and bundle size.

**Risks and trade-offs**

- *It may not be faster.* Graphs have tens of nodes and the TypeScript compiler
  is not a known bottleneck. Benchmark first. If Wasm does not win, the case
  rests on dropping the Node dependency from `render-cli`.
- *Numbers in keys.* Keys hash JavaScript's shortest round-trip number format.
  Rust prints the same digits but formats exponents differently, so the encoder
  needs its own formatter. Object keys must sort by UTF-16 code unit, not by
  Rust's UTF-8 order.
- *`Math.pow`.* Palette colors go through the sRGB curve before hashing.
  JavaScript does not specify the last bit of `pow`, so Rust's result can differ
  and change the key. Both sides need one shared implementation or a 256-entry
  table.
- *Detached views.* Growing Wasm memory invalidates every existing view.
  Zero-copy views must be used immediately and never stored.

---

## 3. Subgraph macros and bounded feedback

**Goal.** Save a group of nodes as a reusable block, and express iterative
effects (reaction-diffusion, ink bleed trails, frame echo) without allowing
cycles in the graph.

**Design**

- *Blocks.* An `.inkblock.json` file holds nodes, edges and a list of promoted
  ports and params. A graph refers to a block by path and content hash.
- *Expansion.* The compiler inlines blocks before the topological sort, so plans
  stay flat and the runtimes do not change. Node ids are not hashed, so an
  expanded block has the same content keys as the same nodes wired by hand and
  shares their cached tiles.
- *`ITERATE_PINGPONG`.* A node that runs a block body a fixed number of times,
  feeding its output back as its input. The count is a validated integer with a
  hard maximum. It reuses the ping-pong runner that `dot_gain@1` uses (5.3).
- *Margins.* A body with radius `r` run `N` times has radius `N · r`. Past a
  threshold the planner switches to full-frame.
- *Frame echo.* State carried between video frames is limited to the previous
  `K` frames, with `K` stored in the plan.

**Invariants.** The graph stays acyclic: `E_CYCLE` still rejects a feedback wire,
and iteration exists only inside this node. Frame echo must keep the rule that
frame 812 rendered alone equals frame 812 of a full run (6.2), so the renderer
replays the `K` preceding frames first.

**Done when**

- A graph using a block and the same graph written out by hand compile to equal
  passes and keys, apart from node ids.
- `dot_gain@1` rebuilt as an `ITERATE_PINGPONG` block matches the built-in kernel
  exactly.
- Tiled and full-frame renders of a reaction-diffusion block are identical.
- Errors inside a block name the block instance as well as the inner node, and
  blocks that include themselves are rejected with the include path.

**Risks and trade-offs**

- *Margins grow quickly.* 100 iterations at radius 1 add 100 px to each side of a
  256 px tile, which is more than three times its area. Reaction-diffusion will
  usually run full-frame and give up tile caching.
- *Seeking gets slower.* Rendering one echo frame costs `K + 1` frames. An
  unbounded echo would be cheaper to play but could not be rendered out of order.
- *Node ids.* Ids allow only `[a-z0-9_]`, so expanded ids need a separator that
  users cannot type, which means a change to the plan schema.

---

## 4. Audio-reactive uniforms

**Goal.** Drive print parameters from a soundtrack, with a video render that
gives the same frames every time.

**Design**

- *Analyze first, render second.* An offline step reads the audio with `ffmpeg`,
  runs `numpy.fft` over windowed blocks and writes one row per video frame:
  `u_bass`, `u_mid`, `u_peak` and `u_transient`, each in `[0, 1]`. Rendering only
  reads this table.
- *Timing.* Frame `n` is at `t = n / fps` with `fps` as an exact fraction. The
  center of its analysis window is computed with integer arithmetic, so 24000/1001
  fps does not drift over a long file.
- *In the graph.* An `AudioFeature` value node outputs a `scalar`, which connects
  to any numeric param. Kernels do not change.
- *In the studio.* Playback reads the same table. A live microphone mode uses the
  Web Audio `AnalyserNode` and is labeled as a preview.
- *Muxing.* `render-video` gains an option to copy the soundtrack into the output.
  In `v0.1.0` it writes video only.

**Invariants.** Value nodes stay on the CPU (2.1). No wall-clock time reaches a
render (invariant 1).

**Done when**

- Rendering frames 0 to 99 and rendering frame 57 alone produce the same frame 57.
- Tests with synthetic input pass: a 60 Hz tone raises only `u_bass`, silence
  gives all zeros, and a click raises `u_transient` on the right frame.
- The studio and `render-cli` read identical values from the same table.

**Risks and trade-offs**

- *`AnalyserNode` cannot be the source of truth.* Its result depends on when it
  is polled and on built-in smoothing. This is why the table exists, at the cost
  of an analysis step before the first render.
- *Per-frame uniforms.* `render-video` currently runs one fixed plan for the
  whole clip. This milestone needs a plan with uniform tracks, and each frame's
  values must be part of its content keys.
- *Cache churn.* An audio-driven param near the source invalidates everything
  below it on each frame. The studio should show which nodes are affected.

---

## 5. MCP server and hot-reload watcher

**Goal.** Let a coding agent in a terminal edit a graph file and see what it did:
the diagnostics, the plan and the picture.

**Design**

- *Watcher.* Watches `*.inkgraph.json`, waits for writes to settle, recompiles,
  and reports diagnostics or the list of passes whose content key changed.
- *MCP server.* A local server over stdio with read-only tools:

  | Tool | Returns |
  | --- | --- |
  | `inspect_plan` | Passes, formats, margins, keys and memory estimate (what `inkgraph inspect --json` prints) |
  | `render_preview` | A PNG at a capped size, rendered by `render-cli` |
  | `diff_golden` | PSNR, SSIM, differing-pixel count and a difference image |

- One long-lived renderer process keeps its GL context and compiled programs
  between calls.

**Invariants.** Errors are data (invariant 5): a broken graph returns the
compiler's diagnostics as a normal tool result. The server compiles through
`graph-core` and never interprets a graph itself (invariant 2).

**Done when**

- A scripted MCP client can break a graph, read the `E_*` code and node ids, fix
  the file and get a preview.
- Saving a file ten times quickly triggers one compile, of the final contents.
- `diff_golden` agrees with the pytest harness on every golden fixture.
- Paths outside the project root are refused, including through symlinks.

**Risks and trade-offs**

- *Updating goldens stays manual.* An agent that can rewrite the expected image
  can make any test pass, so there is no tool for it.
- *Half-written files.* Editors save in different ways (truncate and write, or
  rename over). The watcher keeps the last good plan and marks it stale.
- *GPU state.* A long-lived context can be lost or leak. The server restarts the
  renderer process when a render fails.

---

## 6. Software-GPU exactness and GL tests in CI

**Goal.** Tiled and full-frame renders that match exactly on software renderers
too, so that CI can run the GPU tests.

**The problem.** GitHub's standard runners have no GPU. CI for `v0.1.0`
therefore skips the 60 tests that need an OpenGL context and runs the other 131
Python tests. A software renderer would fix that, but one we tried breaks
invariant 4. We rendered four plans at 700 × 530 through `gl-runtime` in Chrome,
in 256 px and 96 px tiles, and compared them with full-frame renders (2,968,000
pixels in total):

| Texture lookups | SwiftShader: pixels that differ | Apple M2 (Metal) |
| --- | --- | --- |
| `LINEAR` filtering (`v0.1.0`) | 16,916 (max 138 / 255) | 0 |
| Exact lookups in `riso_misregister@1` only | 4,964 (max 138 / 255) | 0 |
| Exact lookups in every kernel | **0** | 0 |

`sampleCanvas()` reads intermediate textures with `LINEAR` filtering. At a pixel
center the neighbors should have zero weight. On SwiftShader the result depends
slightly on the texture's size, so a tile and a full frame disagree, and a
halftone threshold turns a tiny difference into a visible one.

**Design**

- Replace the lookup in `sampleCanvas()` with `texelFetch` for positions on a
  pixel center, and with four `texelFetch` calls and an explicit bilinear mix for
  fractional offsets. The weights come from canvas coordinates, which do not
  depend on tiling. As the table shows, changing `riso_misregister@1` alone is
  not enough.
- Fractional offsets change slightly on real GPUs as well (up to 5 / 255 on the
  M2), so `riso_misregister` becomes `@2`. The integer-offset plan
  was unchanged there.
- Add a CI job with Mesa's `llvmpipe` driver, `INKGRAPH_GL_BACKEND=egl` and
  `INKGRAPH_REQUIRE_GL=1`, so a missing context fails the job instead of skipping
  the tests. The end-to-end `ffmpeg` tests then run in CI too.

**Invariants.** This makes invariant 4 hold on every renderer we test, with no
tolerance added. Invariant 3 holds: both runtimes get the change from the shared
preamble.

**Done when**

- The comparison above gives 0 differing pixels on SwiftShader and on the M2, and
  is a script in the repository.
- All 191 Python tests pass on `llvmpipe` with none skipped.
- Golden images still meet PSNR ≥ 40 dB and SSIM ≥ 0.995 on both `llvmpipe` and
  the M2, without lowering a threshold.

**Risks and trade-offs**

- *`llvmpipe` is untested.* It is a different renderer from SwiftShader and may
  show other differences, for example in `pow` or in float-to-byte rounding.
- *Four fetches instead of one* for fractional offsets. Benchmark the
  2048 × 2048 plan before and after.
- *A software renderer is not a GPU.* This job catches logic errors. Driver bugs
  on real hardware still need a run on real hardware before each release.
