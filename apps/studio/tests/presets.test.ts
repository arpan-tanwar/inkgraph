import { DirtyTracker, compileGraph, type ExecutionPlan, type GraphDocument } from "@inkgraph/graph-core";
import { getKernelMeta } from "@inkgraph/shader-lib";
import { describe, expect, it } from "vitest";

import {
  CONTROL_LIBRARY,
  DEFAULT_PRESET_ID,
  PRESETS,
  PRESET_IDS,
  applyControlUpdate,
  controlApplies,
  getControl,
  getControlValue,
  getPreset,
  isControlId,
  normalizeControlValue,
  plateIdFromUri,
  plateUri,
  withSamplePlate,
  type ControlId,
} from "../src/lib/presets";
import { DEFAULT_SAMPLE_PLATE_ID, SAMPLE_PLATES } from "../src/lib/sample-plates";
import { STUDIO_SHADERS } from "../src/lib/shaders";

function compileOk(doc: GraphDocument): ExecutionPlan {
  const result = compileGraph(doc);
  if (!result.ok) throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
  return result.plan;
}

function passOf(plan: ExecutionPlan, node: string) {
  const pass = plan.passes.find((p) => p.node === node);
  if (pass === undefined) throw new Error(`no pass for ${node}`);
  return pass;
}

function margins(plan: ExecutionPlan): Record<string, number | null | undefined> {
  return Object.fromEntries(plan.passes.map((p) => [p.node, p.margin]));
}

/** Nodes whose content key differs between two documents, as DirtyTracker reports them. */
function dirtyBetween(before: GraphDocument, after: GraphDocument): readonly string[] {
  const tracker = new DirtyTracker();
  tracker.update(compileOk(before));
  return tracker.update(compileOk(after)).dirtyNodes;
}

const EXPECTED_ORDER: Readonly<Record<string, readonly string[]>> = {
  riso_zine: ["paper", "src", "sep_blue", "screen_blue", "misreg_blue", "sep_red", "screen_red", "red_layer", "blue_layer", "out"],
  riso_dot_gain: [
    "paper",
    "src",
    "sep_blue",
    "screen_blue",
    "gain_blue",
    "misreg_blue",
    "sep_red",
    "screen_red",
    "gain_red",
    "red_layer",
    "blue_layer",
    "out",
  ],
  mono_halftone: ["paper", "src", "sep_black", "screen_black", "black_layer", "out"],
};

describe("preset catalog", () => {
  it("ships the three starter presets with deck labels", () => {
    expect(PRESET_IDS).toEqual(["riso_zine", "riso_dot_gain", "mono_halftone"]);
    expect(PRESETS.map((p) => p.label)).toEqual(["01_RISO_ZINE", "02_RISO_DOT_GAIN", "03_MONO_HALFTONE"]);
    expect(getPreset(DEFAULT_PRESET_ID).id).toBe("riso_zine");
  });

  it("points every preset at the default sample plate, sized to it", () => {
    const plate = SAMPLE_PLATES.find((p) => p.id === DEFAULT_SAMPLE_PLATE_ID);
    for (const preset of PRESETS) {
      const src = preset.document.nodes.find((n) => n.type === "ImageSource");
      expect(src?.params["uri"]).toBe(plateUri(DEFAULT_SAMPLE_PLATE_ID));
      expect(preset.document.canvas).toEqual({ width: plate?.width, height: plate?.height });
    }
  });

  it("deep-freezes preset documents and controls", () => {
    for (const preset of PRESETS) {
      expect(Object.isFrozen(preset)).toBe(true);
      expect(Object.isFrozen(preset.document.nodes)).toBe(true);
      for (const node of preset.document.nodes) expect(Object.isFrozen(node.params)).toBe(true);
      expect(() => {
        (preset.document.nodes as unknown as unknown[]).push({});
      }).toThrow(TypeError);
    }
    expect(Object.isFrozen(CONTROL_LIBRARY.screen_lpi.targets)).toBe(true);
  });
});

describe.each(PRESETS.map((p) => [p.id, p] as const))("%s", (id, preset) => {
  const result = compileGraph(preset.document);

  it("compiles with no errors and no warnings", () => {
    expect(result.diagnostics).toEqual([]);
    expect(result.ok).toBe(true);
  });

  const plan = compileOk(preset.document);

  it("emits passes in the expected topological order", () => {
    expect(plan.passes.map((p) => p.node)).toEqual(EXPECTED_ORDER[id]);
    const seen = new Set<string>();
    for (const pass of plan.passes) {
      for (const producer of Object.values(pass.inputs)) expect(seen.has(producer)).toBe(true);
      seen.add(pass.node);
    }
    const last = plan.passes.at(-1);
    expect(last?.node).toBe("out");
    expect(last?.kernel).toBe("output@1");
    // SpotPalette is evaluated on the CPU and folded into uniforms, never a pass.
    expect(plan.passes.some((p) => p.node === "pal")).toBe(false);
  });

  it("uses only kernels that shader-lib ships and the studio bundles", () => {
    for (const pass of plan.passes) {
      const meta = getKernelMeta(pass.kernel);
      expect(meta, pass.kernel).toBeDefined();
      if (meta !== undefined) expect(STUDIO_SHADERS[meta.file], meta.file).toBeTypeOf("string");
    }
  });

  it("gives every pass a unique 64-bit content key", () => {
    const keys = plan.passes.map((p) => p.key);
    for (const key of keys) expect(key).toMatch(/^[0-9a-f]{16}$/);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("is fully tileable with non-negative integer margins", () => {
    for (const pass of plan.passes) {
      expect(pass.fullFrame ?? false).toBe(false);
      expect(Number.isInteger(pass.margin)).toBe(true);
      expect(pass.margin).toBeGreaterThanOrEqual(0);
      expect(Number.isInteger(pass.radius)).toBe(true);
    }
    expect(passOf(plan, "out").margin).toBe(0);
  });

  it("exposes controls that all apply to its document", () => {
    expect(preset.controls.length).toBeGreaterThan(0);
    expect(new Set(preset.controls.map((c) => c.id)).size).toBe(preset.controls.length);
    for (const control of preset.controls) {
      expect(controlApplies(preset.document, control), control.id).toBe(true);
      const value = getControlValue(preset.document, control.id);
      // Every default sits inside the control's range (or is a valid color).
      expect(normalizeControlValue(control, value)).toEqual(typeof value === "string" ? value.toUpperCase() : value);
    }
  });
});

describe("preset specifics", () => {
  it("01_RISO_ZINE: red 15° / cobalt 75° at 85 lpi on 600 dpi, cobalt misregistered (2, -1)", () => {
    const plan = compileOk(getPreset("riso_zine").document);
    expect(passOf(plan, "screen_red").uniforms).toEqual({ u_angleDeg: 15, u_dpi: 600, u_lpi: 85 });
    expect(passOf(plan, "screen_blue").uniforms).toEqual({ u_angleDeg: 75, u_dpi: 600, u_lpi: 85 });
    expect(passOf(plan, "misreg_blue").uniforms).toEqual({ u_offsetPx: [2, -1] });
    expect(passOf(plan, "misreg_blue").radius).toBe(2);
    expect(passOf(plan, "blue_layer").uniforms["u_paletteCount"]).toBe(2);
    expect(passOf(plan, "blue_layer").uniforms["u_inkIndex"]).toBe(1);
    // The 2 px misregistration read bleeds back up the cobalt branch only.
    expect(margins(plan)).toEqual({
      paper: 0,
      src: 2,
      sep_blue: 2,
      screen_blue: 2,
      misreg_blue: 0,
      sep_red: 0,
      screen_red: 0,
      red_layer: 0,
      blue_layer: 0,
      out: 0,
    });
    expect(getControlValue(getPreset("riso_zine").document, "paper_tone")).toBe("#F3EFE6");
  });

  it("02_RISO_DOT_GAIN: two ping-pong dot gain passes per drum at amount 0.22", () => {
    const plan = compileOk(getPreset("riso_dot_gain").document);
    for (const node of ["gain_red", "gain_blue"]) {
      const pass = passOf(plan, node);
      expect(pass.kernel).toBe("dot_gain@1");
      expect(pass.uniforms).toEqual({ u_amount: 0.22, u_iterations: 2 });
      expect(pass.radius).toBe(2);
      expect(getKernelMeta(pass.kernel)?.pingPong).toBe(true);
    }
    expect(passOf(plan, "red_layer").inputs).toEqual({ base: "paper", coverage: "gain_red" });
    expect(passOf(plan, "misreg_blue").inputs).toEqual({ in: "gain_blue" });
    // Dot gain (2) stacks with the misregistration read (2) on the cobalt branch.
    expect(margins(plan)).toMatchObject({ src: 4, sep_blue: 4, screen_blue: 4, gain_blue: 2, sep_red: 2, screen_red: 2, gain_red: 0 });
  });

  it("03_MONO_HALFTONE: one #111111 drum at 45°, 65 lpi", () => {
    const doc = getPreset("mono_halftone").document;
    const plan = compileOk(doc);
    expect(passOf(plan, "screen_black").uniforms).toEqual({ u_angleDeg: 45, u_dpi: 600, u_lpi: 65 });
    expect(passOf(plan, "black_layer").uniforms["u_paletteCount"]).toBe(1);
    expect(getControlValue(doc, "ink_k")).toBe("#111111");
    expect(getControlValue(doc, "paper_tone")).toBe("#F3EFE6");
  });

  it("shares source content keys across presets that read the same plate", () => {
    const keyOf = (id: "riso_zine" | "riso_dot_gain" | "mono_halftone") => passOf(compileOk(getPreset(id).document), "src").key;
    expect(keyOf("riso_zine")).toBe(keyOf("riso_dot_gain"));
    expect(keyOf("riso_zine")).toBe(keyOf("mono_halftone"));
  });
});

describe("applyControlUpdate", () => {
  const zine = getPreset("riso_zine").document;
  const snapshot = structuredClone(zine);

  it("returns a new document and leaves the preset untouched", () => {
    const next = applyControlUpdate(zine, "angle_b", 45);
    expect(next).not.toBe(zine);
    expect(zine).toEqual(snapshot);
    expect(Object.isFrozen(zine.nodes)).toBe(true);
    expect(getControlValue(next, "angle_b")).toBe(45);
    expect(getControlValue(zine, "angle_b")).toBe(75);
    // Only the edited node is copied; every other node object is shared.
    zine.nodes.forEach((node, i) => {
      if (node.id === "screen_blue") expect(next.nodes[i]).not.toBe(node);
      else expect(next.nodes[i]).toBe(node);
    });
    expect(next.edges).toBe(zine.edges);
    expect(next.canvas).toBe(zine.canvas);
  });

  it("dirties only the edited drum's screen and everything downstream of it", () => {
    const next = applyControlUpdate(zine, "angle_b", 45);
    expect(dirtyBetween(zine, next)).toEqual(["blue_layer", "misreg_blue", "out", "screen_blue"]);
  });

  it("dirties both separations when an ink in the shared palette changes", () => {
    const next = applyControlUpdate(zine, "ink_a", "#ff48b0");
    expect(next.nodes.find((n) => n.id === "pal")?.params["inks"]).toEqual(["#FF48B0", "#1E40FF"]);
    expect(zine.nodes.find((n) => n.id === "pal")?.params["inks"]).toEqual(["#FF3B1D", "#1E40FF"]);
    expect(dirtyBetween(zine, next)).toEqual([
      "blue_layer",
      "misreg_blue",
      "out",
      "red_layer",
      "screen_blue",
      "screen_red",
      "sep_blue",
      "sep_red",
    ]);
  });

  it("writes indexed vec2 elements without touching the other component", () => {
    const next = applyControlUpdate(zine, "misreg_y", 3);
    expect(next.nodes.find((n) => n.id === "misreg_blue")?.params["offsetPx"]).toEqual([2, 3]);
    const plan = compileOk(next);
    expect(passOf(plan, "misreg_blue").radius).toBe(3);
    expect(passOf(plan, "src").margin).toBe(3);
    expect(dirtyBetween(zine, next)).toEqual(["blue_layer", "misreg_blue", "out"]);
  });

  it("writes every present target of a multi-target control", () => {
    const next = applyControlUpdate(zine, "screen_lpi", 110);
    const plan = compileOk(next);
    expect(passOf(plan, "screen_red").uniforms["u_lpi"]).toBe(110);
    expect(passOf(plan, "screen_blue").uniforms["u_lpi"]).toBe(110);
    // The same control on the mono preset finds only screen_black.
    const mono = applyControlUpdate(getPreset("mono_halftone").document, "screen_lpi", 110);
    expect(passOf(compileOk(mono), "screen_black").uniforms["u_lpi"]).toBe(110);
  });

  it("re-derives margins when dot gain passes change", () => {
    const gain = getPreset("riso_dot_gain").document;
    const next = applyControlUpdate(gain, "gain_iterations", 4);
    const plan = compileOk(next);
    expect(passOf(plan, "gain_red").uniforms["u_iterations"]).toBe(4);
    expect(passOf(plan, "gain_blue").uniforms["u_iterations"]).toBe(4);
    expect(margins(plan)).toMatchObject({ src: 6, screen_blue: 6, gain_blue: 2, screen_red: 4, gain_red: 0 });
    expect(dirtyBetween(gain, next)).toEqual(["blue_layer", "gain_blue", "gain_red", "misreg_blue", "out", "red_layer"]);
  });

  it("clamps to the control range and rounds integer controls", () => {
    expect(getControlValue(applyControlUpdate(zine, "screen_lpi", 9000), "screen_lpi")).toBe(150);
    expect(getControlValue(applyControlUpdate(zine, "misreg_x", -100), "misreg_x")).toBe(-8);
    const mono = getPreset("mono_halftone").document;
    expect(getControlValue(applyControlUpdate(mono, "screen_dpi", 719.6), "screen_dpi")).toBe(720);
    // Every clamped document still compiles (lpi <= dpi / 2 holds across the ranges).
    compileOk(applyControlUpdate(applyControlUpdate(mono, "screen_dpi", 0), "screen_lpi", 1e6));
  });

  it("returns the same document when nothing changes", () => {
    expect(applyControlUpdate(zine, "angle_b", 75)).toBe(zine);
    expect(applyControlUpdate(zine, "ink_a", "#ff3b1d")).toBe(zine);
  });

  it("rejects values of the wrong kind and non-finite numbers", () => {
    expect(() => applyControlUpdate(zine, "angle_b", "45")).toThrow(TypeError);
    expect(() => applyControlUpdate(zine, "angle_b", Number.NaN)).toThrow(TypeError);
    expect(() => applyControlUpdate(zine, "ink_a", 0xff3b1d)).toThrow(TypeError);
    expect(() => applyControlUpdate(zine, "ink_a", "red")).toThrow(TypeError);
    expect(zine).toEqual(snapshot);
  });

  it("refuses controls with no target in the document", () => {
    expect(() => applyControlUpdate(zine, "gain_amount", 0.5)).toThrow(/does not apply/);
    expect(() => applyControlUpdate(getPreset("mono_halftone").document, "ink_b", "#1E40FF")).toThrow(/does not apply/);
    expect(() => getControlValue(zine, "angle_k")).toThrow(/does not apply/);
  });

  it("covers every library control with at least one preset", () => {
    const used = new Set(PRESETS.flatMap((p) => p.controls.map((c) => c.id)));
    for (const id of Object.keys(CONTROL_LIBRARY)) {
      expect(isControlId(id)).toBe(true);
      expect(used.has(id as ControlId), id).toBe(true);
      expect(getControl(id as ControlId).id).toBe(id);
    }
    expect(isControlId("toString")).toBe(false);
  });
});

describe("withSamplePlate", () => {
  it("swaps the ImageSource uri and canvas without mutating the preset", () => {
    const zine = getPreset("riso_zine").document;
    const next = withSamplePlate(zine, { id: "plate_step_wedge", width: 640, height: 480 });
    expect(next.canvas).toEqual({ width: 640, height: 480 });
    expect(next.nodes.find((n) => n.id === "src")?.params["uri"]).toBe("plate://plate_step_wedge");
    expect(zine.nodes.find((n) => n.id === "src")?.params["uri"]).toBe("plate://plate_botanical_duo");
    expect(plateIdFromUri("plate://plate_step_wedge")).toBe("plate_step_wedge");
    expect(plateIdFromUri("assets/portrait.png")).toBeNull();
    expect(compileOk(next).canvas).toEqual({ width: 640, height: 480 });
  });
});
