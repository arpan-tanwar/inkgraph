# INKGRAPH architecture

This document specifies the graph IR, the compiler in `packages/graph-core`,
and the two runtimes that execute its output. Sections marked **Planned** are
design commitments for later days. They are written down now so that the
Day 1 data model does not have to change to support them.

| Section | Package | Lands |
| --- | --- | --- |
| [1. Graph IR](#1-graph-ir-inkgraphjson) | `graph-core` | Day 1 |
| [2. Port type system](#2-port-type-system) | `graph-core` | Day 1 |
| [3. Compilation pipeline](#3-compilation-pipeline) | `graph-core` | Day 1 |
| [4. Incremental evaluation](#4-incremental-evaluation-planned-day-2) | `graph-core` | Day 2 (planned) |
| [5. WebGL2 runtime](#5-webgl2-runtime-planned-day-3) | `gl-runtime` | Day 3 (planned) |
| [6. Headless renderer and golden images](#6-headless-renderer-and-golden-images-planned-day-6) | `render-cli` | Day 6 (planned) |

---

## Design invariants

These hold everywhere in the codebase and settle most design arguments:

1. **Deterministic.** The same IR bytes produce the same plan bytes. No
   iteration over unordered maps, no wall-clock time, no `Math.random()`.
   Every tie is broken by node id.
2. **Compile once, execute twice.** Only `graph-core` interprets graph
   structure. `gl-runtime` and `render-cli` execute a plan and never re-derive
   order, types or cache keys.
3. **One copy of each kernel.** GLSL lives in `packages/shader-lib` and nowhere
   else. Runtimes may add a version header, never edit kernel bodies.
4. **Tiling is invisible.** A tiled render must match a full-frame render of
   the same plan. Tiling is an optimization and must never show up as a seam.
5. **Errors are data.** The compiler returns a list of structured diagnostics
   (code, message, node and port references). It never throws on bad user
   input.

---

## 1. Graph IR (`*.inkgraph.json`)

A graph file is a JSON document with a format tag, an integer version, a
canvas, a node list and an edge list.

```json
{
  "format": "inkgraph",
  "version": 1,
  "canvas": { "width": 2048, "height": 2048 },
  "nodes": [
    { "id": "paper", "type": "PaperStock", "params": { "tone": "#F3EFE6", "grain": 0.35 } },
    { "id": "src", "type": "ImageSource", "params": { "uri": "assets/portrait.png" } },
    { "id": "pal", "type": "SpotPalette", "params": { "inks": ["#FF3B1D", "#1E40FF"] } },
    { "id": "sep_red", "type": "SpotSeparation", "params": { "inkIndex": 0 } },
    { "id": "sep_blue", "type": "SpotSeparation", "params": { "inkIndex": 1 } },
    { "id": "screen_red", "type": "AMHalftone", "params": { "lpi": 85, "angleDeg": 15, "dpi": 600 } },
    { "id": "screen_blue", "type": "AMHalftone", "params": { "lpi": 85, "angleDeg": 75, "dpi": 600 } },
    { "id": "misreg_blue", "type": "RisoMisregister", "params": { "offsetPx": [2, -1] } },
    { "id": "red_layer", "type": "InkLayer", "params": { "inkIndex": 0 } },
    { "id": "blue_layer", "type": "InkLayer", "params": { "inkIndex": 1 } },
    { "id": "out", "type": "OUTPUT", "params": {} }
  ],
  "edges": [
    { "from": "src.out", "to": "sep_red.image" },
    { "from": "pal.out", "to": "sep_red.palette" },
    { "from": "src.out", "to": "sep_blue.image" },
    { "from": "pal.out", "to": "sep_blue.palette" },
    { "from": "sep_red.out", "to": "screen_red.in" },
    { "from": "sep_blue.out", "to": "screen_blue.in" },
    { "from": "screen_blue.out", "to": "misreg_blue.in" },
    { "from": "paper.out", "to": "red_layer.base" },
    { "from": "screen_red.out", "to": "red_layer.coverage" },
    { "from": "pal.out", "to": "red_layer.palette" },
    { "from": "red_layer.out", "to": "blue_layer.base" },
    { "from": "misreg_blue.out", "to": "blue_layer.coverage" },
    { "from": "pal.out", "to": "blue_layer.palette" },
    { "from": "blue_layer.out", "to": "out.in" }
  ]
}
```

This graph is a two-color Riso print. A source image is separated into red and
blue spot coverage. Each coverage channel is screened at its own angle. 15° and
75° are effectively 30° apart, because a dot screen repeats every 90°, which is
the classic separation for two strong inks and keeps moiré low. The blue drum is knocked 2px out of
register, and the two inks are laid down in order on toned, grainy paper.

### 1.1 Fields

| Field | Type | Rules |
| --- | --- | --- |
| `format` | `"inkgraph"` | Required literal. |
| `version` | integer | IR schema version. Readers reject versions newer than they know and migrate older ones explicitly. |
| `canvas.width`, `canvas.height` | integer | Output size in pixels, `1 ≤ n ≤ 16384`. |
| `nodes[].id` | string | Unique, matches `^[a-z][a-z0-9_]*$`. Ids cannot contain `.`, so `node.port` references are never ambiguous. |
| `nodes[].type` | string | A key in the node registry (`shader-lib` metadata). |
| `nodes[].params` | object | Validated against the node type's parameter schema. Unknown keys are an error, not ignored. |
| `edges[].from` | `"<node>.<port>"` | Must name an **output** port. |
| `edges[].to` | `"<node>.<port>"` | Must name an **input** port. |

Array order in `nodes` and `edges` carries no meaning. The compiler sorts by
id wherever order could leak into the output, so reformatting or reordering a
file never changes the plan.

### 1.2 Node definitions

Each node type is declared once, next to its kernel in `shader-lib`:

```ts
interface NodeDef {
  type: string;                    // "AMHalftone"
  kernel: string | null;           // "am_halftone@1"; null for CPU-evaluated value nodes
  inputs: Record<string, PortDef>; // { in: { type: "mask", required: true } }
  outputs: Record<string, PortDef>;// { out: { type: "mask" } }
  params: ParamSchema;             // ranges, defaults, units
  radius: (params) => number;      // r_node in output pixels (section 4.2)
}
```

The IR stores only instance data: id, type and params. All structural facts,
including which ports exist, their types and the kernel's sampling radius,
come from the registry. A graph file can therefore never contradict the code
that runs it.

---

## 2. Port type system

Ports are statically typed. The compiler checks every edge before ordering
anything.

| Type | Kind | GPU representation | Meaning |
| --- | --- | --- | --- |
| `rgba` | texture | `RGBA16F`, premultiplied alpha, linear light | Color image: paper, ink layers, composites. |
| `mask` | texture | `R8` UNORM | Single-channel coverage in `[0, 1]`: separations, screens, plate masks. |
| `scalar` | value | `float` uniform | A number, such as dot gain amount or a time-driven offset. |
| `vec2` | value | `vec2` uniform | A 2D quantity, such as misregistration offset or screen origin. |
| `palette` | value | `vec4 u_palette[8]` + `int u_paletteCount` | Ordered list of up to 8 spot inks, in linear RGB plus opacity. |

### 2.1 Rules

- **Exact match.** An edge is valid only if the source and target port types
  are identical. There are no implicit coercions. Converting a `mask` to
  `rgba` takes an explicit node such as `MaskToGray` or `InkLayer`, because
  the conversion is itself a print decision: which ink, on what paper?
- **Single driver.** An input port has at most one incoming edge. Output
  ports may fan out freely.
- **Required inputs.** A texture input marked `required` must be connected.
  An unconnected `scalar` or `vec2` input takes the node's param of the same
  name, so any numeric param can be promoted to a port and driven by another
  node without changing the schema.
- **Value nodes stay on the CPU.** Nodes whose outputs are all value-typed
  (`scalar`, `vec2`, `palette`) have `kernel: null` and are evaluated on the
  CPU while the plan is built. They may take only value-typed inputs. This
  rules out GPU readbacks and keeps uniform values deterministic across
  runtimes.

### 2.2 Diagnostics

| Code | Raised when |
| --- | --- |
| `E_SCHEMA` | The document fails structural validation (missing field, wrong JSON type). |
| `E_DUPLICATE_NODE_ID` | Two nodes share an id. |
| `E_UNKNOWN_NODE_TYPE` | `type` is not in the registry. |
| `E_UNKNOWN_PORT` | An edge names a port the node type does not declare, or uses an input as a source (or the reverse). |
| `E_PORT_TYPE_MISMATCH` | Source and target port types differ. The message names both types. |
| `E_INPUT_MULTIPLY_DRIVEN` | More than one edge targets the same input. |
| `E_REQUIRED_INPUT_UNCONNECTED` | A required texture input has no edge. |
| `E_PARAM` | A param is unknown, of the wrong type or out of range. |
| `E_NO_OUTPUT` / `E_MULTIPLE_OUTPUT` | The graph has zero, or more than one, `OUTPUT` node. |
| `E_CYCLE` | The graph contains a directed cycle. Carries the cycle path (section 3.3). |
| `W_UNREACHABLE` | Warning: a node does not contribute to `OUTPUT` and was pruned. |

Each diagnostic is `{ code, severity, message, nodes: string[], ports: string[] }`.
The studio uses `nodes` and `ports` to outline the offending nodes in Riso red.

---

## 3. Compilation pipeline

```mermaid
flowchart TD
    A["Parse JSON and validate schema"] --> B["Resolve nodes and ports against registry"]
    B --> C["Port type check and fan-in rules"]
    C --> D["Kahn topological sort on full graph"]
    D -->|"residual nodes remain"| E["Extract cycle paths (E_CYCLE)"]
    D -->|"all nodes ordered"| F["Reverse reachability from OUTPUT"]
    F --> G["Filter order to live set and emit W_UNREACHABLE"]
    G --> H["Evaluate value nodes on CPU"]
    H --> I["Emit execution plan"]
```

Steps A to C check every node, including ones that will later be pruned, so
the editor can flag a broken branch the user is still wiring up. Any error
stops compilation before a plan is emitted. All diagnostics from the failing
stage are reported together, not just the first.

### 3.1 Kahn's algorithm with deterministic ties

```
indegree[v] = number of incoming edges for every node v
ready       = min-heap of nodes with indegree 0, keyed by id
order       = []
while ready not empty:
    v = ready.pop_min()
    order.append(v)
    for each edge v -> w, visiting w in id order:
        indegree[w] -= 1
        if indegree[w] == 0: ready.push(w)
if len(order) < |V|: graph has a cycle  ->  section 3.3
```

Indegree counts **edges**, not distinct predecessors. If one node feeds two
input ports of the same consumer (say `src.out` into both `mix.a` and
`mix.b`), the consumer starts at indegree 2 and is decremented once per edge. Breaking ties by
id with a min-heap makes the order unique for a given graph. The cost is
O((V + E) log V), which is trivial at graph sizes of hundreds of nodes.

### 3.2 Reachability pruning from `OUTPUT`

Walk the edges backwards from the single `OUTPUT` node (BFS over
predecessors). The visited set is the **live set**. Every other node gets a
`W_UNREACHABLE` warning and is dropped.

Sorting runs on the full graph, before pruning, for two reasons:

1. A cycle in a dead branch is still a broken file. It should be reported
   now, not when the user later connects that branch.
2. Restricting a topological order to any subset of nodes yields a valid
   topological order of the induced subgraph. Filtering `order` to the live
   set is therefore correct and needs no second sort.

### 3.3 Cycle detection with offending paths

When Kahn stops early, the unprocessed nodes (the **residual**) contain every
cycle, plus any nodes downstream of a cycle. A bare "graph has a cycle"
message is useless in a 200-node editor, so the compiler extracts concrete
cycles:

1. Run Tarjan's strongly connected components algorithm on the residual
   subgraph.
2. Every SCC with more than one node, or with a self-edge, contains at least
   one cycle. Nodes that are only downstream of a cycle form singleton SCCs
   and are skipped.
3. For each such SCC, start a DFS at its smallest id and stay inside the SCC
   until the DFS returns to the start node. Visit successors in id order so
   the reported path is deterministic.
4. Emit one `E_CYCLE` per SCC, with the path written at port level so the
   user can see which wire to cut:

```
E_CYCLE: dot_gain.out -> blur.in -> blur.out -> mix.a -> mix.out -> dot_gain.in
```

Each SCC is reported once, with one representative cycle. Listing every
elementary cycle could grow exponentially (Johnson's algorithm) and gives the
user nothing actionable: cutting any one reported wire changes the SCC and
the next compile reports what remains.

### 3.4 Execution plan

The plan is the only thing runtimes consume. It is plain JSON, so
`render-cli` can read it without reimplementing the compiler:

```json
{
  "format": "inkplan",
  "version": 1,
  "canvas": { "width": 2048, "height": 2048 },
  "passes": [
    {
      "node": "sep_red",
      "kernel": "spot_separation@1",
      "inputs": { "image": "src" },
      "uniforms": { "u_inkIndex": 0, "u_palette": [[1.0, 0.044, 0.012, 1.0], [0.013, 0.051, 1.0, 1.0]], "u_paletteCount": 2 },
      "output": { "type": "mask", "format": "R8" },
      "radius": 0,
      "key": "c41e9a07d2b35f18"
    }
  ]
}
```

`inputs` refers to earlier passes by node id. Value-typed inputs have already
been folded into `uniforms`. `radius` and `key` are filled in by the Day 2
stages below. (Palette values are linear-light; `#FF3B1D` linearizes to
roughly `(1.0, 0.044, 0.012)`.)

---

## 4. Incremental evaluation (Planned: Day 2)

Editing one parameter should re-render only the nodes and pixels it affects.
That takes two mechanisms. Content keys answer **which nodes** changed, and
margin propagation answers **which pixels**.

### 4.1 Dirty-generation hashing

Every live node gets a content key, computed in topological order:

```
key(n) = H( kernel id + kernel version,
            canonical(params(n)),
            [ key(input_p) for each texture input port p, in port-name order ],
            canvas size, tile size )
```

`H` is a 64-bit hash (xxHash64 or FNV-1a 64) over a canonical byte encoding
of params: sorted keys, shortest round-trip float formatting, no
whitespace. Uniforms resolved from value nodes are hashed as values, so a
`scalar` from an oscillator changes the key exactly when its value changes.
The node id is deliberately not hashed.

This is a Merkle construction, which gives the useful properties directly:

- Changing a param on node `n` changes `key(n)` and the key of every node
  downstream of `n`. Nothing upstream changes.
- Undoing an edit restores the old keys exactly, so cached tiles from before
  the edit become valid again with no extra bookkeeping.
- Two identical subgraphs anywhere in the graph share cache entries.

The **dirty generation** is a monotonically increasing counter owned by the
studio session. Each edit bumps it and records `{ generation, dirtyNodes }`,
where `dirtyNodes` is the set of nodes whose key changed. The viewport
schedules only tiles whose key at the current generation is missing from the
cache, and it drops in-flight work tagged with an older generation. That is
what keeps the UI responsive while a slider is being dragged.

`render-cli` never computes keys. It reads them from the plan, which avoids
an entire class of bugs where JS and Python disagree on hashing.

### 4.2 Tile margin-bleed propagation

Neighborhood kernels (blur, dot gain, ink spread, misregistration) read pixels
beyond the pixel they write. Each node type declares a sampling radius
`r_node` in pixels, the maximum distance between an output pixel and any
input pixel it reads. For an integer offset this is `max(|dx|, |dy|)`; a
fractional offset sampled bilinearly rounds up and adds one. For a separable
Gaussian it is the kernel half-width (`ceil(3σ)`).

**Forward: dirty-region dilation.** If an edit changes region $R_{\text{in}}$
of a node's input, the node's output changes in at most

$$R_{\text{out}} = R_{\text{in}} + r_{\text{node}}$$

where `+` means growing the rectangle by `r_node` on every side (a Minkowski
sum with a square). At a node with several dirty inputs, the result is the
union (bounding box) of each input's dilated region. Propagating this forward
from the edited node gives the exact set of output tiles to invalidate.

**Backward: required margin.** To compute one output tile, each upstream node
must produce a larger tile. With $m$ the margin a node's output must cover:

$$m_{\text{out}}(\texttt{OUTPUT}) = 0, \qquad m_{\text{in}}(n) = m_{\text{out}}(n) + r_n, \qquad m_{\text{out}}(n) = \max_{c \,\in\, \text{consumers}(n)} m_{\text{in}}(c)$$

Taking the max covers every path in the DAG. Computing this in reverse
topological order is a single O(V + E) pass. For the example graph in section
1, `misreg_blue` (r = 2) is the only node with a non-zero radius, so every
node upstream of it on the blue path renders 256 + 2·2 = 260 px tiles.

```mermaid
flowchart LR
    S["screen_blue (margin 2)"] --> M["misreg_blue (r = 2)"]
    M --> L["blue_layer (r = 0, margin 0)"]
    L --> O["OUTPUT (margin 0)"]
```

**Keeping tiling invisible (invariant 4):**

- Kernels sample in **canvas** coordinates, and out-of-canvas reads clamp to
  the canvas edge, never to the tile edge. A tile on the border then sees the
  same neighbors as a full-frame render.
- Procedural noise (paper grain, ink mottling) uses integer hashes of canvas
  pixel coordinates (`uvec2` → `uint`, PCG-style), not `fract(sin(x))`,
  whose result varies between GPU vendors.
- A node whose radius is unbounded, such as an auto-levels pass that reads a
  global histogram, declares `radius: Infinity`. The planner then evaluates it
  full-frame and treats its output as the tile source for downstream nodes.

---

## 5. WebGL2 runtime (Planned: Day 3)

`packages/gl-runtime` executes a plan on a `WebGL2RenderingContext`. It has
no knowledge of graphs, only of passes.

### 5.1 Textures

- Every intermediate texture is allocated with **`texStorage2D`**: immutable
  format and size, a single mip level. Immutable storage lets the driver skip
  per-draw completeness checks and makes allocation failures happen up front.
- `rgba` uses `RGBA16F`. Rendering into a float format requires
  `EXT_color_buffer_float`. Without it the runtime falls back to `RGBA8`, warns
  once, and accepts the banding. `mask` uses `R8`, which is color-renderable
  in core WebGL2.
- Linear filtering of 16-bit float textures is core in WebGL2. The runtime
  never uses 32-bit float textures, so it does not need
  `OES_texture_float_linear`.

### 5.2 FBO resource aliasing

A pass output is live from the pass that writes it to the last pass that
reads it. These liveness intervals come straight from the plan order.
Textures are pooled by `(format, width, height)`, and within each pool a
linear-scan allocator reuses a texture as soon as its previous contents are
dead. The number of physical textures per pool is the maximum number of
overlapping intervals, which for chain-like print graphs is usually 2 or 3,
regardless of node count. Each pooled texture keeps one framebuffer object
attached for its lifetime, because re-attaching textures to a shared FBO every
pass is the slower path on most drivers.

Outputs that the tile cache wants to keep (5.4) are **pinned** and taken out
of the aliasing pool until they are evicted.

### 5.3 Ping-pong passes

WebGL forbids sampling a texture that is attached to the bound framebuffer
(a feedback loop). Multi-pass kernels therefore alternate between two
textures, A → B → A:

- separable Gaussian blur: horizontal pass, then vertical pass
- iterative ink spread / dot-gain diffusion: N iterations of a 3×3 stencil

The pass's assigned output texture is one half of the pair. The other half is
a scratch texture borrowed from the aliasing pool for the duration of that
pass only, and the iteration count is arranged so the last write lands in the
output texture.

### 5.4 LRU tile cache

- Key: `(contentKey, tileX, tileY)`. Value: a pinned texture holding the
  tile's interior (margins are not cached).
- Tile size 256 × 256. One `RGBA16F` tile is 512 KiB. With a 2 px margin the
  rendered tile is 260 × 260, about 528 KiB in flight.
- The budget is in bytes (default 256 MiB, configurable). On insert, the
  cache evicts least-recently-used entries until the total fits, and returns
  their textures to the aliasing pool.
- Only **checkpoint** outputs are cached: `OUTPUT`, plus any node whose kernel
  declares itself expensive or whose output fans out to more than one
  consumer. Caching every intermediate would spend the budget on cheap
  passes.
- Because keys are content hashes (4.1), cache invalidation is never done
  explicitly. Stale entries become unreachable and age out.

### 5.5 Shader conventions

All kernels are GLSL ES 3.00 fragment shaders with `precision highp float;`,
one fullscreen-triangle vertex shader shared by every pass, and the uniforms
`u_canvasSize`, `u_tileOrigin` and `u_tileSize`, which kernels use to convert
`gl_FragCoord` into canvas coordinates.

---

## 6. Headless renderer and golden images (Planned: Day 6)

`services/render-cli` is a Python 3.12 project with its own `pyproject.toml`
and virtual environment. It reads an `inkplan` JSON file and the kernels from
`packages/shader-lib`, then renders stills or video without a browser.

### 6.1 GL context and kernel loading

- `moderngl.create_standalone_context()` uses the platform default on macOS.
  On headless Linux it uses `backend="egl"`, so no X server is needed.
- moderngl targets desktop OpenGL 3.3 core, which does not accept
  `#version 300 es`. The loader replaces only the first line with
  `#version 330 core` and defines `INKGRAPH_DESKTOP`. Kernel bodies are
  untouched (invariant 3). Desktop GLSL 1.30 and later accepts `precision`
  qualifiers and ignores them, so the rest of the source compiles as is.
- The executor follows the same plan, aliasing and margin rules as
  `gl-runtime`. Kernels sample in canvas coordinates and use integer-hash
  noise, so it produces the same image.

### 6.2 Raw-frame pipe to ffmpeg

Frames are never written to disk as intermediates. The CLI starts one
`ffmpeg` process and streams raw pixels to its stdin:

```sh
ffmpeg -f rawvideo -pix_fmt rgba -s 2048x2048 -framerate 24 -i - \
       -vf vflip,setparams=color_primaries=bt709:color_trc=bt709 \
       -c:v libx264 -pix_fmt yuv420p -crf 16 \
       -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
       -color_range tv out.mp4
```

- `fbo.read(components=4, dtype="f1")` returns rows bottom-up (OpenGL's
  origin is the lower left). `-vf vflip` corrects this inside ffmpeg instead
  of in a per-frame numpy copy.
- The BT.709 flags keep spot colors accurate. Without them ffmpeg converts
  RGB to YUV with the BT.601 matrix and leaves the file untagged, so a player
  that assumes BT.709 shows `#FF3B1D` as `#FF4A18`. `-colorspace` selects and
  tags the matrix, `-color_range tv` tags limited range. The primaries and
  transfer tags need `setparams` as well: raw frames carry no color metadata,
  and ffmpeg 8 copies those two fields from the frames and ignores the output
  options for them.
- High bit-depth deliverables read `dtype="nu2"` (normalized 16-bit) and pipe
  as `-pix_fmt rgba64le` into 16-bit PNG or ProRes 4444. In moderngl 5.12
  `"u2"` means an integer format, and reading a normalized framebuffer with it
  raises `GL_INVALID_OPERATION`.
- Time is derived only from the frame index: `t = frame / fps`, with `fps` as
  an exact rational (`24000/1001`, not `23.976`). Re-rendering frame 812 on
  its own produces exactly the frame 812 that a full run produces.
- Writes to the pipe block, which gives natural backpressure: the GPU never
  gets more than one frame ahead of the encoder.

The frames entering the pipe match the browser's. On an Apple M2,
`services/render-cli` and `packages/gl-runtime` (WebGL2 in Chrome, ANGLE on
Metal) rendered the same seven plans at 78.80 to 108.34 dB PSNR, or bit for bit
in two cases, all with SSIM 1.000000. This was a one-off comparison, not part
of the test suite.

### 6.3 Golden-image harness

Each fixture is a compiled plan, the expected PNG, and thresholds, listed in
`services/render-cli/tests/golden/manifest.json`. `pytest` renders each plan
and compares the result against the expected image:

| Metric | Definition | Default threshold |
| --- | --- | --- |
| PSNR | $10 \log_{10}\left(\text{MAX}^2 / \text{MSE}\right)$ over RGB | ≥ 40 dB |
| SSIM | Wang et al. (2004) on luma, 11×11 Gaussian window, σ = 1.5 (`skimage.metrics.structural_similarity` with `gaussian_weights=True`, `use_sample_covariance=False`) | ≥ 0.995 |

Exact byte equality is the wrong test across GPUs and drivers, because
float rounding in `RGBA16F` legitimately differs. PSNR catches broad color
or exposure shifts. SSIM catches structural regressions such as a halftone
rotated by the wrong angle or a seam at a tile edge, which can still score a
high PSNR.

The harness also runs one **self-consistency** check that needs no golden
file: every fixture is rendered both tiled and full-frame on the same device,
and the two results must be identical (PSNR = ∞). This is the direct test of
invariant 4.

Golden files are regenerated only with an explicit `--update-golden` flag,
and the diff is reviewed like code. The self-consistency check still runs in
that mode, so a tiling bug cannot be recorded as a golden.
