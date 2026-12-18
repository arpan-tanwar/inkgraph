// mask_to_gray@1 -- MaskToGray node. Input: mask. Output: rgba.
//
// Previews coverage as black ink on white paper: coverage 0 is white,
// coverage 1 is black. The value is linear light and fully opaque, so the
// premultiplied and straight forms coincide.
//
// u_in  input coverage.

uniform sampler2D u_in;

void main() {
  float coverage = clamp(sampleCanvas(u_in, inkCanvasCoord()).r, 0.0, 1.0);
  fragColor = vec4(vec3(1.0 - coverage), 1.0);
}
