// spot_separation@1 -- SpotSeparation node. Output: mask (coverage in .r).
//
// Separates a premultiplied linear image into the coverage of one spot ink,
// using perceptual OKLab geometry:
//
//   1. Each ink i defines a tint ramp in OKLab, the segment from paper
//      (white) to the full ink color.
//   2. tint_i  = projection of the pixel onto ramp i, in [0, 1].
//   3. share_i = softmax over inks of -dist_i^2 / tau, where dist_i is the
//      distance from the pixel to ramp i. A pixel that sits on one ramp goes
//      to that ink; a color between ramps is shared.
//   4. coverage = tint_k * share_k * alpha.
//
// u_image         rgba input.
// u_palette[8]    inks, linear RGB + opacity.
// u_paletteCount  number of valid palette entries (1..8).
// u_inkIndex      which ink this pass separates.

uniform sampler2D u_image;
uniform vec4 u_palette[8];
uniform int u_paletteCount;
uniform int u_inkIndex;

const float INK_SHARE_TAU = 0.02;
const vec3 PAPER_LAB = vec3(1.0, 0.0, 0.0);

// Returns (tint, squared distance) of `lab` against the ramp paper -> ink.
vec2 inkRamp(vec3 lab, vec3 inkLab) {
  vec3 axis = inkLab - PAPER_LAB;
  float len2 = max(dot(axis, axis), 1e-8);
  float t = clamp(dot(lab - PAPER_LAB, axis) / len2, 0.0, 1.0);
  vec3 d = lab - (PAPER_LAB + axis * t);
  return vec2(t, dot(d, d));
}

void main() {
  vec4 src = unpremultiply(sampleCanvas(u_image, inkCanvasCoord()));
  vec3 lab = linearRgbToOklab(clamp(src.rgb, 0.0, 1.0));

  int count = clamp(u_paletteCount, 1, 8);
  int slot = clamp(u_inkIndex, 0, count - 1);

  float minDist2 = 1e9;
  for (int i = 0; i < 8; ++i) {
    if (i >= count) break;
    vec2 r = inkRamp(lab, linearRgbToOklab(clamp(u_palette[i].rgb, 0.0, 1.0)));
    minDist2 = min(minDist2, r.y);
  }

  float total = 0.0;
  float mine = 0.0;
  float tint = 0.0;
  for (int i = 0; i < 8; ++i) {
    if (i >= count) break;
    vec2 r = inkRamp(lab, linearRgbToOklab(clamp(u_palette[i].rgb, 0.0, 1.0)));
    float w = exp(-(r.y - minDist2) / INK_SHARE_TAU);
    total += w;
    if (i == slot) {
      mine = w;
      tint = r.x;
    }
  }

  float coverage = clamp(tint * (mine / total) * src.a, 0.0, 1.0);
  fragColor = vec4(coverage, 0.0, 0.0, 1.0);
}
