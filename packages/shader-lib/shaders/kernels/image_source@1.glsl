// image_source@1 -- ImageSource node. Output: rgba (premultiplied, linear).
//
// u_source  the decoded image resource ("image" in the plan's resources),
//           uploaded as RGBA8 with straight (non-premultiplied) alpha,
//           sRGB-encoded, top row first, with no Y flip and no browser
//           color-space conversion. The image is stretched to the canvas.

uniform sampler2D u_source;

void main() {
  vec4 texel = sampleCanvasImage(u_source, inkCanvasCoord());
  vec4 straight = vec4(srgbToLinear(texel.rgb), clamp(texel.a, 0.0, 1.0));
  fragColor = premultiply(straight);
}
