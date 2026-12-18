// paper_grain_blend@1 -- Tactile paper grain print FX. Input: rgba.
// Output: rgba (premultiplied, linear).
//
// Overlays deterministic multi-octave grain on an image. The grain is built
// from PCG-hashed value noise on canvas pixels (three octaves plus per-pixel
// tooth) and blended with the overlay operator in sRGB-encoded space, where
// "lighten the peaks, darken the valleys" reads evenly across tones.
//
// u_in      rgba input.
// u_amount  blend strength in [0, 1].
// u_scale   size of the coarsest grain feature in canvas pixels.
// u_seed    integer seed; different seeds give independent grain fields.

uniform sampler2D u_in;
uniform float u_amount;
uniform float u_scale;
uniform int u_seed;

float grainField(vec2 p, uint seed) {
  float scale = max(u_scale, 1.0);
  float g = 0.0;
  float weight = 0.5;
  float total = 0.0;
  for (int octave = 0; octave < 3; ++octave) {
    uint octaveSeed = pcgHash(seed + uint(octave) * 0x632BE5ABu);
    g += weight * inkValueNoise(p / scale, octaveSeed);
    total += weight;
    scale = max(scale * 0.5, 1.0);
    weight *= 0.5;
  }
  float tooth = inkHash01(inkPixel(p), seed ^ 0xA511E9B3u);
  return mix(g / total, tooth, 0.25);
}

vec3 overlay(vec3 base, float blend) {
  vec3 lo = 2.0 * base * blend;
  vec3 hi = 1.0 - 2.0 * (1.0 - base) * (1.0 - blend);
  return mix(hi, lo, vec3(lessThan(base, vec3(0.5))));
}

void main() {
  vec2 p = inkCanvasCoord();
  vec4 src = unpremultiply(sampleCanvas(u_in, p));

  float grain = grainField(p, uint(u_seed));
  vec3 encoded = linearToSrgb(clamp(src.rgb, 0.0, 1.0));
  vec3 blended = mix(encoded, overlay(encoded, grain), clamp(u_amount, 0.0, 1.0));

  fragColor = premultiply(vec4(srgbToLinear(clamp(blended, 0.0, 1.0)), src.a));
}
