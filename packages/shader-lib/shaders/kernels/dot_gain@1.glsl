// dot_gain@1 -- DotGain node. Input: mask. Output: mask.
//
// ONE iteration of a 3x3 ink-spread stencil (architecture.md 5.3). The
// runtime ping-pongs this pass u_iterations times (A -> B -> A ...), arranged
// so the last write lands in the pass's output texture. Each iteration reads
// 1 px further, so the node's radius equals u_iterations.
//
// Ink only spreads outward: coverage grows where neighbors carry ink, and
// never shrinks. The per-iteration strength is chosen so that the total gain
// after all iterations is u_amount, independent of the iteration count; more
// iterations spread the same gain over a wider rim.
//
// u_in          input coverage (the previous iteration's output).
// u_amount      total dot gain strength in [0, 1].
// u_iterations  number of ping-pong iterations the runtime performs (>= 1).

uniform sampler2D u_in;
uniform float u_amount;
uniform int u_iterations;

void main() {
  vec2 p = inkCanvasCoord();
  float center = sampleCanvas(u_in, p).r;

  // Edge neighbors weigh 2, corner neighbors 1 (normalized by 12).
  float edges = sampleCanvas(u_in, p + vec2(1.0, 0.0)).r
              + sampleCanvas(u_in, p + vec2(-1.0, 0.0)).r
              + sampleCanvas(u_in, p + vec2(0.0, 1.0)).r
              + sampleCanvas(u_in, p + vec2(0.0, -1.0)).r;
  float corners = sampleCanvas(u_in, p + vec2(1.0, 1.0)).r
                + sampleCanvas(u_in, p + vec2(-1.0, 1.0)).r
                + sampleCanvas(u_in, p + vec2(1.0, -1.0)).r
                + sampleCanvas(u_in, p + vec2(-1.0, -1.0)).r;
  float neighbors = (2.0 * edges + corners) / 12.0;

  float n = float(max(u_iterations, 1));
  float strength = 1.0 - pow(1.0 - clamp(u_amount, 0.0, 0.999), 1.0 / n);

  float spread = center + strength * neighbors * (1.0 - center);
  fragColor = vec4(clamp(spread, 0.0, 1.0), 0.0, 0.0, 1.0);
}
