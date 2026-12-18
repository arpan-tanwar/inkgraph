// INKGRAPH fragment preamble: precision, runtime uniforms, canvas-space
// sampling and deterministic integer hashing. Included first by every kernel.
//
// Coordinate convention (architecture.md 4.2, 5.5)
// ------------------------------------------------
// Canvas space is in pixels with the origin at the lower-left corner of the
// canvas (OpenGL convention); pixel (i, j) has its center at (i + 0.5, j + 0.5).
//
//   u_canvasSize  full canvas size in pixels.
//   u_tileOrigin  canvas position of the lower-left corner of the current
//                 render target, margins included (may be negative).
//   u_tileSize    size of the current render target in pixels, margins included.
//
// A full-frame render uses u_tileOrigin = (0, 0) and u_tileSize = u_canvasSize.
//
// Texture inputs of a tiled pass are concentric with the render target: every
// texture of one tile job covers the same tile interior plus a symmetric
// margin, so an input of size S has its lower-left corner at
//   u_tileOrigin + 0.5 * (u_tileSize - S).
// sampleCanvas() derives that from textureSize(), so no per-input uniforms are
// needed. Reads outside the canvas clamp to the canvas edge, never to the tile
// edge, which keeps tiling invisible (invariant 4).
//
// Noise never uses trigonometric hashing (vendor-dependent). All procedural
// variation comes from PCG integer hashes of integer canvas pixel coordinates.

precision highp float;
precision highp int;
precision highp sampler2D;

uniform vec2 u_canvasSize;
uniform vec2 u_tileOrigin;
uniform vec2 u_tileSize;

layout(location = 0) out vec4 fragColor;

// Canvas-space position of the current fragment (a pixel center).
vec2 inkCanvasCoord() {
  return u_tileOrigin + gl_FragCoord.xy;
}

// Normalized canvas coordinate in [0, 1] (lower-left origin).
vec2 inkCanvasUv(vec2 canvasPos) {
  return canvasPos / u_canvasSize;
}

// Clamp a canvas position to the centers of the canvas edge pixels.
vec2 inkClampToCanvas(vec2 canvasPos) {
  return clamp(canvasPos, vec2(0.5), u_canvasSize - vec2(0.5));
}

// Sample an intermediate (tile or full-frame) texture at a canvas position.
vec4 sampleCanvas(sampler2D tex, vec2 canvasPos) {
  vec2 texSize = vec2(textureSize(tex, 0));
  vec2 texOrigin = u_tileOrigin + 0.5 * (u_tileSize - texSize);
  vec2 p = inkClampToCanvas(canvasPos);
  return texture(tex, (p - texOrigin) / texSize);
}

// Sample an external resource that spans the whole canvas (e.g. a decoded
// image). Resources are uploaded top row first, without a Y flip, so the
// vertical axis is flipped here, once, identically in both runtimes.
vec4 sampleCanvasImage(sampler2D tex, vec2 canvasPos) {
  vec2 uv = inkCanvasUv(inkClampToCanvas(canvasPos));
  return texture(tex, vec2(uv.x, 1.0 - uv.y));
}

// Integer canvas pixel containing a canvas position. Negative coordinates
// (margin pixels left of / below the canvas) keep their two's-complement bit
// pattern, so hashes stay well defined everywhere.
uvec2 inkPixel(vec2 canvasPos) {
  return uvec2(ivec2(floor(canvasPos)));
}

// PCG hash (Jarzynski & Olano, "Hash Functions for GPU Rendering", JCGT 2020).
uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

// 2D -> 1D PCG hash by nesting.
uint pcg2d(uvec2 p) {
  return pcgHash(p.x + pcgHash(p.y));
}

// Uniform float in [0, 1) with 24 exact bits from an integer pixel coordinate.
float inkHash01(uvec2 p) {
  return float(pcg2d(p) >> 8u) * (1.0 / 16777216.0);
}

// Seeded variant: decorrelates independent noise layers.
float inkHash01(uvec2 p, uint seed) {
  return float(pcgHash(pcg2d(p) ^ pcgHash(seed)) >> 8u) * (1.0 / 16777216.0);
}

// Smooth value noise on an integer lattice, in [0, 1]. `p` is in lattice
// units (canvas pixels divided by the feature size).
float inkValueNoise(vec2 p, uint seed) {
  vec2 cell = floor(p);
  vec2 f = p - cell;
  ivec2 c = ivec2(cell);
  float a = inkHash01(uvec2(c), seed);
  float b = inkHash01(uvec2(c + ivec2(1, 0)), seed);
  float d = inkHash01(uvec2(c + ivec2(0, 1)), seed);
  float e = inkHash01(uvec2(c + ivec2(1, 1)), seed);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}
