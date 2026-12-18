// oklab_duotone@1 -- Duotone print FX. Input: rgba. Output: rgba.
//
// Maps perceptual lightness (OKLab L) onto a two-ink ramp interpolated in
// OKLab, so midtones stay clean instead of going muddy as an RGB lerp would.
//
// u_image           rgba input.
// u_shadowColor     ramp color at L = 0, linear RGB + opacity.
// u_highlightColor  ramp color at L = 1, linear RGB + opacity.
// u_contrast        slope of the ramp around L = 0.5 (1 = neutral).

uniform sampler2D u_image;
uniform vec4 u_shadowColor;
uniform vec4 u_highlightColor;
uniform float u_contrast;

void main() {
  vec4 src = unpremultiply(sampleCanvas(u_image, inkCanvasCoord()));
  float lightness = linearRgbToOklab(clamp(src.rgb, 0.0, 1.0)).x;
  float t = clamp((lightness - 0.5) * max(u_contrast, 0.0) + 0.5, 0.0, 1.0);

  vec3 shadowLab = linearRgbToOklab(clamp(u_shadowColor.rgb, 0.0, 1.0));
  vec3 highlightLab = linearRgbToOklab(clamp(u_highlightColor.rgb, 0.0, 1.0));
  vec3 rgb = clamp(oklabToLinearRgb(mix(shadowLab, highlightLab, t)), 0.0, 1.0);

  float rampAlpha = clamp(mix(u_shadowColor.a, u_highlightColor.a, t), 0.0, 1.0);
  fragColor = premultiply(vec4(rgb, src.a * rampAlpha));
}
