// riso_misregister@1 -- RisoMisregister node. Input: mask. Output: mask.
//
// Shifts a plate by u_offsetPx canvas pixels: content at canvas position x
// moves to x + u_offsetPx. Integer offsets read exact texels; fractional
// offsets are filtered bilinearly (radius ceil(|offset|) + 1, see
// graph-core offsetRadius). Reads beyond the canvas clamp to the canvas edge.
//
// u_in        input coverage.
// u_offsetPx  plate offset in canvas pixels.

uniform sampler2D u_in;
uniform vec2 u_offsetPx;

void main() {
  float coverage = sampleCanvas(u_in, inkCanvasCoord() - u_offsetPx).r;
  fragColor = vec4(clamp(coverage, 0.0, 1.0), 0.0, 0.0, 1.0);
}
