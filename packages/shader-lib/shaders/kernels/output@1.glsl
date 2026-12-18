// output@1 -- OUTPUT node. Input: rgba. Output: display (RGBA8).
//
// Final encode for display and PNG/video export: unpremultiply, then apply
// the sRGB transfer function. Alpha is written straight (non-premultiplied),
// which is what PNG and the ffmpeg rawvideo pipe (architecture.md 6.2) expect.
//
// u_in  final composite, premultiplied linear rgba.

uniform sampler2D u_in;

void main() {
  vec4 straight = unpremultiply(sampleCanvas(u_in, inkCanvasCoord()));
  vec3 encoded = linearToSrgb(clamp(straight.rgb, 0.0, 1.0));
  fragColor = vec4(encoded, clamp(straight.a, 0.0, 1.0));
}
