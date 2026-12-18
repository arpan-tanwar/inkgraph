// INKGRAPH shared fullscreen-triangle vertex shader (architecture.md 5.5).
//
// No #version line: the assembler prepends "#version 300 es" (WebGL2) or
// "#version 330 core" + INKGRAPH_DESKTOP (moderngl). Draw with 3 vertices and
// no vertex attributes: drawArrays(TRIANGLES, 0, 3) in WebGL2, or
// vertex_array(program, []).render(vertices=3) in moderngl.
//
// gl_VertexID 0, 1, 2 maps to clip-space (-1,-1), (3,-1), (-1,3): one triangle
// that covers the whole [-1, 1] viewport, so every render-target pixel is
// shaded exactly once with no diagonal seam.

precision highp float;
precision highp int;

void main() {
  vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
