// am_halftone@1 -- AMHalftone node. Input: mask. Output: mask.
//
// Classic amplitude-modulated round-dot screen. Canvas pixels are treated as
// device pixels at u_dpi, so one screen cell is u_dpi / u_lpi pixels wide.
// The screen is anchored at the canvas origin and rotated by u_angleDeg, so
// it is a pure function of canvas position and repeats seamlessly across
// tiles. Radius 0: only the pixel's own coverage is read.
//
// Tone-exact dot growth: the threshold of a point at distance r from the cell
// center is the area of the dot (a disk clipped to the unit cell) that just
// reaches it, so a flat coverage c inks exactly fraction c of each cell. The
// dot edge is anti-aliased analytically over one pixel (no derivatives, which
// would depend on 2x2 quad alignment and so on the tile origin).
//
// u_in        input coverage.
// u_lpi       screen ruling in lines per inch.
// u_angleDeg  screen angle in degrees.
// u_dpi       device resolution in dots (canvas pixels) per inch.

uniform sampler2D u_in;
uniform float u_lpi;
uniform float u_angleDeg;
uniform float u_dpi;

const float INK_PI = 3.14159265358979;

// Area of a disk of radius r centered in the unit cell, clipped to the cell.
float dotArea(float r) {
  if (r <= 0.5) return INK_PI * r * r;
  if (r >= 0.70710678) return 1.0;
  float h = sqrt(r * r - 0.25);
  return INK_PI * r * r - 4.0 * (r * r * acos(0.5 / r) - 0.5 * h);
}

// d(dotArea)/dr.
float dotAreaSlope(float r) {
  if (r <= 0.5) return 2.0 * INK_PI * r;
  if (r >= 0.70710678) return 0.0;
  return 2.0 * INK_PI * r - 8.0 * r * acos(0.5 / r);
}

void main() {
  vec2 p = inkCanvasCoord();
  float coverage = clamp(sampleCanvas(u_in, p).r, 0.0, 1.0);

  float cellPx = max(u_dpi / max(u_lpi, 1e-3), 1.0);
  float theta = radians(u_angleDeg);
  float c = cos(theta);
  float s = sin(theta);
  vec2 q = mat2(c, -s, s, c) * p / cellPx; // rotate canvas into screen space
  vec2 f = fract(q) - 0.5;                 // position within the cell
  float r = length(f);

  float threshold = dotArea(r);
  // Width of one pixel expressed in threshold units.
  float aaWidth = max(dotAreaSlope(r) / cellPx, 1e-4);
  float inked = clamp((coverage - threshold) / aaWidth + 0.5, 0.0, 1.0);

  if (coverage <= 0.0) inked = 0.0;
  if (coverage >= 1.0) inked = 1.0;
  fragColor = vec4(inked, 0.0, 0.0, 1.0);
}
