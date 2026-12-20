/**
 * Every GLSL source the studio renders with, as a `ShaderSourceMap` for
 * `@inkgraph/gl-runtime`.
 *
 * The files are imported straight out of `packages/shader-lib/shaders/`
 * through the package's `./shaders/*` export, as raw strings (Vite `?raw`).
 * Nothing is copied into `apps/studio`: the bytes Vite bundles are the same
 * bytes `services/render-cli` and the golden-image tests read (invariant 3).
 *
 * Keys are paths relative to `shaders/`, exactly as `allShaderFiles()` in
 * the shader-lib manifest lists them; `tests/shaders.test.ts` checks that the
 * two sets match and that every string equals the file on disk.
 */
import type { ShaderSourceMap } from "@inkgraph/shader-lib";

import colorGlsl from "@inkgraph/shader-lib/shaders/common/color.glsl?raw";
import fullscreenVertGlsl from "@inkgraph/shader-lib/shaders/common/fullscreen.vert.glsl?raw";
import preambleGlsl from "@inkgraph/shader-lib/shaders/common/preamble.glsl?raw";
import amHalftoneGlsl from "@inkgraph/shader-lib/shaders/kernels/am_halftone@1.glsl?raw";
import dotGainGlsl from "@inkgraph/shader-lib/shaders/kernels/dot_gain@1.glsl?raw";
import imageSourceGlsl from "@inkgraph/shader-lib/shaders/kernels/image_source@1.glsl?raw";
import inkLayerGlsl from "@inkgraph/shader-lib/shaders/kernels/ink_layer@1.glsl?raw";
import maskToGrayGlsl from "@inkgraph/shader-lib/shaders/kernels/mask_to_gray@1.glsl?raw";
import oklabDuotoneGlsl from "@inkgraph/shader-lib/shaders/kernels/oklab_duotone@1.glsl?raw";
import orderedDitherGlsl from "@inkgraph/shader-lib/shaders/kernels/ordered_dither@1.glsl?raw";
import outputGlsl from "@inkgraph/shader-lib/shaders/kernels/output@1.glsl?raw";
import paperGrainBlendGlsl from "@inkgraph/shader-lib/shaders/kernels/paper_grain_blend@1.glsl?raw";
import paperStockGlsl from "@inkgraph/shader-lib/shaders/kernels/paper_stock@1.glsl?raw";
import risoMisregisterGlsl from "@inkgraph/shader-lib/shaders/kernels/riso_misregister@1.glsl?raw";
import spotSeparationGlsl from "@inkgraph/shader-lib/shaders/kernels/spot_separation@1.glsl?raw";

/** Shader sources keyed by manifest path (relative to `packages/shader-lib/shaders/`), sorted. */
export const STUDIO_SHADERS: ShaderSourceMap = Object.freeze({
  "common/color.glsl": colorGlsl,
  "common/fullscreen.vert.glsl": fullscreenVertGlsl,
  "common/preamble.glsl": preambleGlsl,
  "kernels/am_halftone@1.glsl": amHalftoneGlsl,
  "kernels/dot_gain@1.glsl": dotGainGlsl,
  "kernels/image_source@1.glsl": imageSourceGlsl,
  "kernels/ink_layer@1.glsl": inkLayerGlsl,
  "kernels/mask_to_gray@1.glsl": maskToGrayGlsl,
  "kernels/oklab_duotone@1.glsl": oklabDuotoneGlsl,
  "kernels/ordered_dither@1.glsl": orderedDitherGlsl,
  "kernels/output@1.glsl": outputGlsl,
  "kernels/paper_grain_blend@1.glsl": paperGrainBlendGlsl,
  "kernels/paper_stock@1.glsl": paperStockGlsl,
  "kernels/riso_misregister@1.glsl": risoMisregisterGlsl,
  "kernels/spot_separation@1.glsl": spotSeparationGlsl,
});

/** Total size of the bundled GLSL in bytes (UTF-16 code units; the sources are ASCII). */
export function shaderSourceBytes(sources: ShaderSourceMap = STUDIO_SHADERS): number {
  let total = 0;
  for (const text of Object.values(sources)) total += text.length;
  return total;
}
