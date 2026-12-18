// paper_stock@1 -- PaperStock node. Output: rgba (premultiplied, linear).
//
// Toned paper with a canvas-space fiber and grain texture. All variation comes
// from PCG integer hashes of canvas pixels, so tiles line up exactly.
//
// u_tone   paper tone, linear RGB + opacity (from #RRGGBB in graph-core).
// u_grain  grain strength in [0, 1].

uniform vec4 u_tone;
uniform float u_grain;

void main() {
  vec2 p = inkCanvasCoord();
  uvec2 px = inkPixel(p);

  // Per-pixel tooth: the finest grain of the sheet.
  float tooth = inkHash01(px, 0x9E3779B9u);
  // Fibers: value noise stretched along x (machine direction).
  float fiber = inkValueNoise(vec2(p.x / 22.0, p.y / 2.5), 0x85EBCA6Bu);
  // Cloudy formation: large, soft density variation.
  float mottle = inkValueNoise(p / 96.0, 0xC2B2AE35u);

  float n = 0.45 * tooth + 0.35 * fiber + 0.20 * mottle; // in [0, 1], mean ~0.5
  float shade = 1.0 + u_grain * 0.16 * (n - 0.5) * 2.0;

  vec3 rgb = max(u_tone.rgb * shade, vec3(0.0));
  float a = clamp(u_tone.a, 0.0, 1.0);
  fragColor = vec4(rgb * a, a);
}
