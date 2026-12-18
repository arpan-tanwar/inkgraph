// ink_layer@1 -- InkLayer node. Inputs: rgba base, mask coverage.
// Output: rgba (premultiplied, linear).
//
// Lays one translucent spot ink over the base, like a stencil drum laying
// ink on paper. With k = coverage * ink opacity:
//
//   over opaque base:  rgb = base.rgb * mix(1, ink.rgb, k)   (multiply overprint)
//   over empty base:   rgb = ink.rgb * k, alpha = k
//
// Both cases are one formula in premultiplied space, so partially
// transparent bases blend correctly.
//
// u_base          rgba base (paper or earlier ink layers).
// u_coverage      mask coverage for this ink.
// u_palette[8]    inks, linear RGB + opacity.
// u_paletteCount  number of valid palette entries (1..8).
// u_inkIndex      which ink to lay down.

uniform sampler2D u_base;
uniform sampler2D u_coverage;
uniform vec4 u_palette[8];
uniform int u_paletteCount;
uniform int u_inkIndex;

void main() {
  vec2 p = inkCanvasCoord();
  vec4 base = sampleCanvas(u_base, p);
  float coverage = clamp(sampleCanvas(u_coverage, p).r, 0.0, 1.0);

  int count = clamp(u_paletteCount, 1, 8);
  vec4 ink = u_palette[clamp(u_inkIndex, 0, count - 1)];
  vec3 inkRgb = clamp(ink.rgb, 0.0, 1.0);
  float k = coverage * clamp(ink.a, 0.0, 1.0);

  vec3 rgb = base.rgb * mix(vec3(1.0), inkRgb, k) + (1.0 - base.a) * inkRgb * k;
  float a = base.a + (1.0 - base.a) * k;
  fragColor = vec4(rgb, a);
}
