// ordered_dither@1 -- Ordered (Bayer) dither print FX. Input: mask.
// Output: mask.
//
// Quantizes coverage to u_levels levels with a Bayer threshold matrix tiled
// in canvas pixel coordinates, so the pattern is identical across tiles.
// The matrix entry is computed exactly from the pixel's bits:
//
//   M(x, y) = sum_i m2(x_i, y_i) * 4^(n - 1 - i),  m2 = [[0, 2], [3, 1]]
//
// where x_i, y_i are bit i of the pixel coordinate and n = log2(size). For
// n = 2 this yields the classic 4x4 matrix (row 0: 0 8 2 10).
//
// u_in          input coverage.
// u_levels      number of output levels (>= 2; 2 = pure on/off).
// u_matrixSize  Bayer matrix size: 4 or 8 (other values fall back to 4).
// u_spread      0 = plain rounding, 1 = full dither.

uniform sampler2D u_in;
uniform float u_levels;
uniform int u_matrixSize;
uniform float u_spread;

// Bayer index in [0, size^2) for pixel `px`, size = 2^bits.
uint bayerIndex(uvec2 px, int bits) {
  uint v = 0u;
  for (int i = 0; i < 3; ++i) {
    if (i >= bits) break;
    uint xb = (px.x >> uint(i)) & 1u;
    uint yb = (px.y >> uint(i)) & 1u;
    uint m2 = ((xb ^ yb) << 1u) | yb;
    v |= m2 << uint(2 * (bits - 1 - i));
  }
  return v;
}

void main() {
  vec2 p = inkCanvasCoord();
  float coverage = clamp(sampleCanvas(u_in, p).r, 0.0, 1.0);

  int bits = u_matrixSize == 8 ? 3 : 2;
  float cells = float(1 << (2 * bits));
  // Masking with & (inside bayerIndex) is a correct modulo even for negative
  // margin pixels, because inkPixel keeps the two's-complement bit pattern.
  float threshold = (float(bayerIndex(inkPixel(p), bits)) + 0.5) / cells;
  threshold = mix(0.5, threshold, clamp(u_spread, 0.0, 1.0));

  float steps = max(floor(u_levels + 0.5), 2.0) - 1.0;
  float scaled = coverage * steps;
  float level = floor(scaled);
  level += (scaled - level) > threshold ? 1.0 : 0.0;
  fragColor = vec4(clamp(level / steps, 0.0, 1.0), 0.0, 0.0, 1.0);
}
