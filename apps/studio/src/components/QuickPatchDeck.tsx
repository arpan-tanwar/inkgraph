/**
 * Quick Patch Deck: the tactile control deck to the right of the darkroom.
 *
 * PATCH: plate + preset selectors and the preset's live controls (faders,
 * steppers, spot-ink swatches), every edit going through `applyControlUpdate`.
 * PLAN: the compiled `ExecutionPass` list in execution order, with a fluoro
 * DIRTY dot on every node whose content key changed on the last update, and
 * the compiler's diagnostics.
 */
import type { Diagnostic, ExecutionPlan, GraphDocument } from "@inkgraph/graph-core";
import { memo, useEffect, useId, useRef, useState, type ChangeEvent, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent } from "react";

import {
  controlApplies,
  getControlValue,
  type ColorControl,
  type ControlGroup,
  type ControlId,
  type ControlValue,
  type NumberControl,
  type Preset,
  type PresetId,
} from "../lib/presets";
import { ACCEPTED_IMAGE_TYPES } from "../lib/image-sources";
import { SAMPLE_PLATES, type SamplePlateId } from "../lib/sample-plates";

export type DeckTab = "patch" | "plan";

export interface QuickPatchDeckProps {
  readonly presets: readonly Preset[];
  readonly presetId: PresetId;
  readonly plateId: SamplePlateId | null;
  /** Shown in place of a plate when an upload is active. */
  readonly uploadName: string | null;
  readonly uploadError: string | null;
  readonly doc: GraphDocument;
  readonly plan: ExecutionPlan | null;
  readonly diagnostics: readonly Diagnostic[];
  readonly dirtyNodes: ReadonlySet<string>;
  readonly generation: number;
  readonly onSelectPreset: (id: PresetId) => void;
  readonly onSelectPlate: (id: SamplePlateId) => void;
  readonly onUploadFile: (file: File) => void;
  readonly onControlChange: (id: ControlId, value: ControlValue) => void;
  readonly onReset: () => void;
}

const GROUP_LABEL: Readonly<Record<ControlGroup, string>> = {
  ink: "INK DRUMS",
  screen: "SCREEN",
  press: "PRESS",
  stock: "STOCK",
};

const GROUP_ORDER: readonly ControlGroup[] = ["ink", "screen", "press", "stock"];

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function decimalsOf(step: number): number {
  const text = String(step);
  const dot = text.indexOf(".");
  return dot === -1 ? 0 : text.length - dot - 1;
}

function NumberField({ control, value, onChange }: { readonly control: NumberControl; readonly value: number; readonly onChange: (id: ControlId, v: number) => void }) {
  const id = useId();
  const digits = decimalsOf(control.step);
  const fill = ((value - control.min) / (control.max - control.min)) * 100;
  const showStepper = control.integer || control.unit === "px";
  const nudge = (dir: 1 | -1, big: boolean): void => {
    const step = control.step * (big ? 10 : 1);
    onChange(control.id, Number((value + dir * step).toFixed(digits)));
  };
  return (
    <div className="ctl" data-kind="number">
      <div className="ctl__head">
        <label className="ctl__label hw-label" htmlFor={id}>
          {control.label}
        </label>
        <output className="ctl__value" htmlFor={id}>
          {value.toFixed(digits)}
          {control.unit !== undefined ? <span className="ctl__unit">{control.unit}</span> : null}
        </output>
      </div>
      <div className="ctl__row">
        {showStepper ? (
          <button type="button" className="ctl__step" aria-label={`Decrease ${control.label}`} onClick={(e) => nudge(-1, e.shiftKey)} disabled={value <= control.min}>
            −
          </button>
        ) : null}
        <input
          id={id}
          className="fader"
          type="range"
          min={control.min}
          max={control.max}
          step={control.step}
          value={value}
          style={{ "--fill": `${fill}%` } as CSSProperties}
          onChange={(e: ChangeEvent<HTMLInputElement>) => onChange(control.id, Number(e.target.value))}
          aria-describedby={`${id}-hint`}
        />
        {showStepper ? (
          <button type="button" className="ctl__step" aria-label={`Increase ${control.label}`} onClick={(e) => nudge(1, e.shiftKey)} disabled={value >= control.max}>
            +
          </button>
        ) : null}
      </div>
      <p className="ctl__hint" id={`${id}-hint`}>
        {control.hint}
      </p>
    </div>
  );
}

const HEX = /^#?[0-9A-Fa-f]{6}$/;

function ColorField({ control, value, onChange }: { readonly control: ColorControl; readonly value: string; readonly onChange: (id: ControlId, v: string) => void }) {
  const id = useId();
  const [draft, setDraft] = useState(value);
  const editing = useRef(false);
  useEffect(() => {
    if (!editing.current) setDraft(value);
  }, [value]);

  const commit = (): void => {
    editing.current = false;
    const v = draft.trim();
    if (HEX.test(v)) onChange(control.id, (v.startsWith("#") ? v : `#${v}`).toUpperCase());
    else setDraft(value);
  };

  return (
    <div className="ctl" data-kind="color">
      <div className="ctl__head">
        <label className="ctl__label hw-label" htmlFor={id}>
          {control.label}
        </label>
      </div>
      <div className="ctl__row">
        <span className="swatch" style={{ background: value }}>
          <input
            type="color"
            className="swatch__input"
            value={value.toLowerCase()}
            aria-label={`${control.label} color picker`}
            onChange={(e) => onChange(control.id, e.target.value.toUpperCase())}
          />
        </span>
        <input
          id={id}
          className="hexin hw-mono"
          type="text"
          inputMode="text"
          spellCheck={false}
          autoComplete="off"
          maxLength={7}
          value={draft}
          aria-invalid={!HEX.test(draft.trim())}
          onFocus={() => {
            editing.current = true;
          }}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e: ReactKeyboardEvent<HTMLInputElement>) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") {
              setDraft(value);
              editing.current = false;
              e.currentTarget.blur();
            }
          }}
        />
      </div>
      <p className="ctl__hint">{control.hint}</p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function PatchTab(props: QuickPatchDeckProps) {
  const { presets, presetId, plateId, uploadName, uploadError, doc, onSelectPreset, onSelectPlate, onUploadFile, onControlChange, onReset } = props;
  const fileRef = useRef<HTMLInputElement>(null);
  const preset = presets.find((p) => p.id === presetId) ?? presets[0];
  if (preset === undefined) return null;
  const live = preset.controls.filter((c) => controlApplies(doc, c));

  return (
    <div className="deck__body">
      <fieldset className="deck__section">
        <legend className="deck__legend hw-label">
          <span className="deck__num">A</span> SAMPLE PLATE
        </legend>
        <div className="plates">
          {SAMPLE_PLATES.map((p) => (
            <button
              key={p.id}
              type="button"
              className="plate-btn"
              aria-pressed={plateId === p.id}
              onClick={() => onSelectPlate(p.id)}
              title={p.description}
            >
              {p.label}
            </button>
          ))}
          <button type="button" className="plate-btn plate-btn--upload" aria-pressed={uploadName !== null} onClick={() => fileRef.current?.click()}>
            {uploadName !== null ? `UP // ${uploadName}` : "UPLOAD PLATE..."}
          </button>
          <input
            ref={fileRef}
            type="file"
            accept={ACCEPTED_IMAGE_TYPES.join(",")}
            className="visually-hidden"
            tabIndex={-1}
            aria-hidden="true"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file !== undefined) onUploadFile(file);
              e.target.value = "";
            }}
          />
        </div>
        {uploadError !== null ? <p className="deck__error hw-mono">{uploadError}</p> : null}
        <p className="deck__note">Or drop a PNG / JPEG / WebP onto the darkroom.</p>
      </fieldset>

      <fieldset className="deck__section">
        <legend className="deck__legend hw-label">
          <span className="deck__num">B</span> PRESET
        </legend>
        <div className="presets" role="radiogroup" aria-label="Preset">
          {presets.map((p) => (
            <button key={p.id} type="button" role="radio" aria-checked={p.id === presetId} className="preset-btn" onClick={() => onSelectPreset(p.id)}>
              {p.label}
            </button>
          ))}
        </div>
        <p className="deck__desc">{preset.description}</p>
      </fieldset>

      <fieldset className="deck__section deck__section--controls">
        <legend className="deck__legend hw-label">
          <span className="deck__num">C</span> PATCH
          <button type="button" className="hw-btn hw-btn--sm deck__reset" onClick={onReset}>
            RESET
          </button>
        </legend>
        {GROUP_ORDER.map((group) => {
          const controls = live.filter((c) => c.group === group);
          if (controls.length === 0) return null;
          return (
            <div key={group} className="ctl-group">
              <h3 className="ctl-group__title hw-label">{GROUP_LABEL[group]}</h3>
              {controls.map((c) => {
                const value = getControlValue(doc, c.id);
                return c.kind === "number" ? (
                  <NumberField key={c.id} control={c} value={value as number} onChange={onControlChange} />
                ) : (
                  <ColorField key={c.id} control={c} value={value as string} onChange={onControlChange} />
                );
              })}
            </div>
          );
        })}
      </fieldset>
    </div>
  );
}

function PlanTab({ plan, diagnostics, dirtyNodes, generation }: QuickPatchDeckProps) {
  const errors = diagnostics.filter((d) => d.severity === "error");
  const warnings = diagnostics.filter((d) => d.severity === "warning");
  return (
    <div className="deck__body">
      <div className="plan__summary hw-mono">
        <span>GEN {String(generation).padStart(4, "0")}</span>
        <span>{plan === null ? "NO PLAN" : `${plan.passes.length} PASSES`}</span>
        <span className="plan__dirty-count">
          <span className="dirty-dot" data-on={dirtyNodes.size > 0} aria-hidden="true" /> {dirtyNodes.size} DIRTY
        </span>
      </div>

      {diagnostics.length > 0 ? (
        <ul className="diag" aria-label="Compiler diagnostics">
          {[...errors, ...warnings].map((d, i) => (
            <li key={`${d.code}-${i}`} className="diag__item" data-severity={d.severity}>
              <span className="diag__code hw-label">{d.code}</span>
              <span className="diag__msg">{d.message}</span>
            </li>
          ))}
        </ul>
      ) : null}

      {plan !== null ? (
        <ol className="passes" aria-label="Execution passes in order">
          {plan.passes.map((p, i) => {
            const dirty = dirtyNodes.has(p.node);
            return (
              <li key={p.node} className="pass" data-dirty={dirty}>
                <span className="pass__idx">{String(i).padStart(2, "0")}</span>
                <span className="pass__main">
                  <span className="pass__node">
                    {p.node}
                    <span className="dirty-dot" data-on={dirty} title={dirty ? "Content key changed on the last update" : "Clean"} />
                    {dirty ? <span className="visually-hidden">dirty</span> : null}
                  </span>
                  <span className="pass__kernel">{p.kernel}</span>
                  <span className="pass__meta">
                    <span className="pill" data-format={p.output.format}>
                      {p.output.format}
                    </span>
                    <span>m {p.margin ?? "–"}</span>
                    <span>r {p.radius === null ? "∞" : p.radius}</span>
                    {p.fullFrame === true ? <span className="pill pill--ff">FULLFRAME</span> : null}
                    <span className="pass__key" title={p.key ?? ""}>
                      #{p.key?.slice(0, 8) ?? "--------"}
                    </span>
                  </span>
                </span>
              </li>
            );
          })}
        </ol>
      ) : null}
    </div>
  );
}

function QuickPatchDeckImpl(props: QuickPatchDeckProps) {
  const [tab, setTab] = useState<DeckTab>("patch");
  const baseId = useId();
  const tabs: readonly { readonly id: DeckTab; readonly label: string }[] = [
    { id: "patch", label: "PATCH" },
    { id: "plan", label: "PLAN" },
  ];
  const onTabKey = (e: ReactKeyboardEvent<HTMLButtonElement>): void => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next = tab === "patch" ? "plan" : "patch";
      setTab(next);
      document.getElementById(`${baseId}-tab-${next}`)?.focus();
    }
  };
  return (
    <aside className="deck" aria-label="Quick patch deck">
      <div className="deck__tabs" role="tablist" aria-label="Deck mode">
        {tabs.map((t) => (
          <button
            key={t.id}
            id={`${baseId}-tab-${t.id}`}
            type="button"
            role="tab"
            className="deck__tab"
            aria-selected={tab === t.id}
            aria-controls={`${baseId}-panel`}
            tabIndex={tab === t.id ? 0 : -1}
            onClick={() => setTab(t.id)}
            onKeyDown={onTabKey}
          >
            {t.label}
            {t.id === "plan" && props.dirtyNodes.size > 0 ? <span className="dirty-dot" data-on="true" aria-hidden="true" /> : null}
          </button>
        ))}
      </div>
      <div id={`${baseId}-panel`} role="tabpanel" aria-labelledby={`${baseId}-tab-${tab}`} className="deck__panel">
        {tab === "patch" ? <PatchTab {...props} /> : <PlanTab {...props} />}
      </div>
    </aside>
  );
}

export const QuickPatchDeck = memo(QuickPatchDeckImpl);
