/**
 * Stage 1 shell: a boot panel that proves the bundle is wired end to end
 * (kernels bundled from shader-lib, presets compiling through graph-core,
 * sample plates registered). Stage 2 replaces it with the Darkroom Viewport,
 * Telemetry Bar, Split-Wipe Loupe, Pixel Probe and Quick Patch Deck.
 */
import { compileGraph } from "@inkgraph/graph-core";
import { KERNEL_MANIFEST } from "@inkgraph/shader-lib";
import { useMemo } from "react";

import { PRESETS } from "./lib/presets";
import { SAMPLE_PLATES } from "./lib/sample-plates";
import { STUDIO_SHADERS, shaderSourceBytes } from "./lib/shaders";

interface BootCheck {
  readonly label: string;
  readonly detail: string;
  readonly ok: boolean;
}

function runBootChecks(): readonly BootCheck[] {
  const missing = KERNEL_MANIFEST.filter((k) => STUDIO_SHADERS[k.file] === undefined).map((k) => k.id);
  const checks: BootCheck[] = [
    {
      label: "KERNELS",
      detail:
        missing.length === 0
          ? `${KERNEL_MANIFEST.length} kernels / ${Object.keys(STUDIO_SHADERS).length} files / ${(shaderSourceBytes() / 1024).toFixed(1)} KiB GLSL`
          : `missing ${missing.join(", ")}`,
      ok: missing.length === 0,
    },
  ];
  for (const preset of PRESETS) {
    const result = compileGraph(preset.document);
    checks.push({
      label: preset.label,
      detail: result.ok
        ? `${result.plan.passes.length} passes / ${preset.controls.length} controls`
        : (result.diagnostics[0]?.message ?? "compile failed"),
      ok: result.ok,
    });
  }
  checks.push({
    label: "PLATES",
    detail: SAMPLE_PLATES.map((p) => p.label).join("  "),
    ok: SAMPLE_PLATES.length > 0,
  });
  return checks;
}

export function App() {
  const checks = useMemo(runBootChecks, []);
  const allOk = checks.every((c) => c.ok);

  return (
    <main className="boot">
      <header className="boot__bezel hw-bezel">
        <span className="hw-label">INKGRAPH</span>
        <span className="hw-label boot__status">
          <span className="hw-led" data-state={allOk ? "live" : "error"} aria-hidden="true" />
          {allOk ? "ON PRESS" : "FAULT"}
        </span>
      </header>

      <section className="boot__panel hw-panel" aria-labelledby="boot-title">
        <p className="hw-label boot__kicker">STAGE 1 // SELF-TEST</p>
        <h1 id="boot-title" className="hw-display boot__title">
          POCKET PRESS
        </h1>
        <ul className="boot__checks">
          {checks.map((c) => (
            <li key={c.label} className="boot__check">
              <span className="hw-led" data-state={c.ok ? "live" : "error"} aria-hidden="true" />
              <span className="hw-label">{c.label}</span>
              <span className="hw-mono boot__detail">{c.detail}</span>
              <span className="visually-hidden">{c.ok ? "pass" : "fail"}</span>
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
