/**
 * NodeCard: one hardware module on the patchbay.
 *
 *   header    drag handle: index + code stamp, node id, node type, fluoro
 *             DIRTY LED, inline BYP switch (bypassable nodes only) and the
 *             pull-tab remove button (never on OUTPUT)
 *   diag      vermilion strip naming the first compiler diagnostic that
 *             references this node (the whole card is outlined in red too)
 *   ports     square jacks straddling the card edges, inputs left and
 *             outputs right, colored by port type; while a cable is being
 *             patched, compatible jacks ring and incompatible ones dim
 *   controls  the node's key params as knobs, detent switches and ink chips
 *   footer    MiniHistogram of the node's deterministic transfer curve
 *
 * The card is positioned in world space by the patchbay; every gesture is
 * reported upward, so the card itself holds no editing state.
 */
import { OUTPUT_NODE_TYPE, type Diagnostic, type GraphNode, type NodeDef, type PortType } from "@inkgraph/graph-core";
import { memo, useCallback, type CSSProperties, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";

import { NODE_WIDTH, type NodePosition } from "../lib/graph-layout";
import { PORT_COLORS, PORT_LABELS, getCatalogEntry } from "../lib/graph-ops";
import { plateIdFromUri } from "../lib/presets";
import { ColorChipControl, DetentSwitch, MiniHistogram, RotaryKnob, type DetentOption } from "./controls";

export type JackDirection = "in" | "out";

/** What every card needs to know about the cable currently being patched. */
export interface WireHint {
  /** Output endpoint the cable starts at. */
  readonly from: string;
  readonly type: PortType;
  /** Input endpoints the cable may be dropped on. */
  readonly compatible: ReadonlySet<string>;
  /** Input jack under the cursor, if any. */
  readonly hover: string | null;
  /** Input whose cable was lifted for re-patching (drawn empty meanwhile). */
  readonly lifted: string | null;
}

export interface NodeCardProps {
  readonly node: GraphNode;
  readonly def: NodeDef | undefined;
  readonly index: number;
  readonly position: NodePosition;
  readonly selected: boolean;
  readonly dirty: boolean;
  readonly bypassed: boolean;
  readonly canBypass: boolean;
  readonly diagnostics: readonly Diagnostic[];
  /** Input endpoints that currently have a cable plugged in (document-wide). */
  readonly driven: ReadonlySet<string>;
  readonly wire: WireHint | null;
  /** Inks on the palette patched into this node, for ink-index switches. */
  readonly inkCount: number | null;
  /** Jack that just refused a cable (flashes red). */
  readonly rejected: string | null;
  readonly onHeaderPointerDown: (e: ReactPointerEvent<HTMLElement>, nodeId: string) => void;
  readonly onJackPointerDown: (e: ReactPointerEvent<HTMLButtonElement>, endpoint: string, dir: JackDirection) => void;
  /** Keyboard activation of a jack (Enter / Space). */
  readonly onJackActivate: (endpoint: string, dir: JackDirection) => void;
  readonly onParamChange: (nodeId: string, key: string, value: unknown) => void;
  readonly onParamCommit: () => void;
  readonly onToggleBypass: (nodeId: string) => void;
  readonly onRemove: (nodeId: string) => void;
  readonly cardRef: (nodeId: string, el: HTMLElement | null) => void;
}

const KNOB_SIZE = 38;

const DPI_OPTIONS: readonly DetentOption<number>[] = [
  { value: 300, label: "300", title: "300 dpi drum" },
  { value: 600, label: "600", title: "600 dpi drum" },
  { value: 1200, label: "1200", title: "1200 dpi imagesetter" },
];

const ITERATION_OPTIONS: readonly DetentOption<number>[] = [1, 2, 4, 6].map((n) => ({
  value: n,
  label: String(n),
  title: `${n} diffusion pass${n === 1 ? "" : "es"}`,
}));

function num(params: Readonly<Record<string, unknown>>, key: string, fallback: number): number {
  const v = params[key];
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function pair(params: Readonly<Record<string, unknown>>, key: string): readonly [number, number] {
  const v = params[key];
  return Array.isArray(v) && typeof v[0] === "number" && typeof v[1] === "number" ? [v[0], v[1]] : [0, 0];
}

function hexOr(v: unknown, fallback: string): string {
  return typeof v === "string" && /^#[0-9A-Fa-f]{6}$/.test(v) ? v.toUpperCase() : fallback;
}

// ---------------------------------------------------------------------------
// Inline controls
// ---------------------------------------------------------------------------

interface ControlsProps {
  readonly node: GraphNode;
  readonly inkCount: number | null;
  readonly set: (key: string, value: unknown) => void;
  /** A discrete change: set and close the undo step. */
  readonly setNow: (key: string, value: unknown) => void;
  readonly commit: () => void;
}

function inkOptions(count: number): readonly DetentOption<number>[] {
  return Array.from({ length: count }, (_, i) => ({ value: i, label: String(i), title: `Ink ${i} of the patched palette` }));
}

function CardControls({ node, inkCount, set, setNow, commit }: ControlsProps) {
  const p = node.params;
  switch (node.type) {
    case "AMHalftone":
      return (
        <div className="nc__controls nc__controls--row">
          <RotaryKnob label="LPI" value={num(p, "lpi", 85)} min={20} max={300} step={1} size={KNOB_SIZE} onChange={(v) => set("lpi", v)} onCommit={commit} />
          <RotaryKnob
            label="ANGLE"
            value={num(p, "angleDeg", 45)}
            min={-90}
            max={90}
            step={0.5}
            unit="°"
            size={KNOB_SIZE}
            onChange={(v) => set("angleDeg", v)}
            onCommit={commit}
          />
          <DetentSwitch label="DPI" options={DPI_OPTIONS} value={num(p, "dpi", 600)} onChange={(v) => setNow("dpi", v)} className="nc__detent nc__detent--v" />
        </div>
      );
    case "RisoMisregister": {
      const [dx, dy] = pair(p, "offsetPx");
      return (
        <div className="nc__controls">
          <div className="nc__knobs">
            <RotaryKnob label="DX" value={dx} min={-8} max={8} step={0.5} unit="px" size={KNOB_SIZE} onChange={(v) => set("offsetPx", [v, dy])} onCommit={commit} />
            <RotaryKnob label="DY" value={dy} min={-8} max={8} step={0.5} unit="px" size={KNOB_SIZE} onChange={(v) => set("offsetPx", [dx, v])} onCommit={commit} />
          </div>
        </div>
      );
    }
    case "DotGain":
      return (
        <div className="nc__controls nc__controls--row">
          <RotaryKnob label="AMOUNT" value={num(p, "amount", 0.15)} min={0} max={1} step={0.01} size={KNOB_SIZE} onChange={(v) => set("amount", v)} onCommit={commit} />
          <DetentSwitch label="PASSES" options={ITERATION_OPTIONS} value={num(p, "iterations", 2)} onChange={(v) => setNow("iterations", v)} className="nc__detent" />
        </div>
      );
    case "PaperStock":
      return (
        <div className="nc__controls nc__controls--row">
          <ColorChipControl label="TONE" value={hexOr(p["tone"], "#F3EFE6")} onChange={(hex) => set("tone", hex)} onCommit={commit} className="nc__chip" />
          <RotaryKnob label="GRAIN" value={num(p, "grain", 0.25)} min={0} max={1} step={0.01} size={KNOB_SIZE} onChange={(v) => set("grain", v)} onCommit={commit} />
        </div>
      );
    case "SpotPalette": {
      const inks = Array.isArray(p["inks"]) ? (p["inks"] as readonly unknown[]) : [];
      return (
        <div className="nc__controls nc__inks">
          {inks.map((ink, i) => (
            <ColorChipControl
              key={i}
              label={`INK ${i}`}
              value={hexOr(ink, "#111111")}
              onChange={(hex) => set("inks", inks.map((old, j) => (j === i ? hex : old)))}
              onCommit={commit}
              className="nc__chip nc__chip--inline"
            />
          ))}
        </div>
      );
    }
    case "SpotSeparation":
    case "InkLayer": {
      const idx = Math.max(0, Math.round(num(p, "inkIndex", 0)));
      const count = Math.min(8, Math.max(inkCount ?? 2, idx + 1));
      return (
        <div className="nc__controls">
          <DetentSwitch label="INK INDEX" options={inkOptions(count)} value={idx} onChange={(v) => setNow("inkIndex", v)} className="nc__detent" />
        </div>
      );
    }
    case "ScalarValue":
      return (
        <div className="nc__controls nc__controls--row">
          <RotaryKnob label="VALUE" value={num(p, "value", 0.5)} min={0} max={1} step={0.01} size={KNOB_SIZE} onChange={(v) => set("value", v)} onCommit={commit} />
        </div>
      );
    case "Vec2Value": {
      const [x, y] = pair(p, "value");
      return (
        <div className="nc__controls">
          <div className="nc__knobs">
            <RotaryKnob label="X" value={x} min={-8} max={8} step={0.5} size={KNOB_SIZE} onChange={(v) => set("value", [v, y])} onCommit={commit} />
            <RotaryKnob label="Y" value={y} min={-8} max={8} step={0.5} size={KNOB_SIZE} onChange={(v) => set("value", [x, v])} onCommit={commit} />
          </div>
        </div>
      );
    }
    case "ImageSource": {
      const uri = typeof p["uri"] === "string" ? p["uri"] : "";
      const plate = plateIdFromUri(uri);
      return (
        <div className="nc__controls">
          <p className="nc__readout hw-mono" title={uri}>
            <span className="hw-label">COPY</span> {plate !== null ? plate.toUpperCase() : "UPLOAD"}
          </p>
        </div>
      );
    }
    case OUTPUT_NODE_TYPE:
      return (
        <div className="nc__controls">
          <p className="nc__readout hw-mono">
            <span className="hw-label">TO</span> DARKROOM
          </p>
        </div>
      );
    default:
      return null;
  }
}

// ---------------------------------------------------------------------------
// Jacks
// ---------------------------------------------------------------------------

type JackState = "idle" | "driven" | "compatible" | "incompatible" | "hover" | "origin" | "rejected";

function jackState(endpoint: string, dir: JackDirection, driven: boolean, wire: WireHint | null, rejected: string | null): JackState {
  if (rejected === endpoint) return "rejected";
  if (wire !== null) {
    if (dir === "out") return wire.from === endpoint ? "origin" : "incompatible";
    if (wire.hover === endpoint) return wire.compatible.has(endpoint) ? "hover" : "rejected";
    if (wire.compatible.has(endpoint)) return "compatible";
    if (wire.lifted === endpoint) return "idle";
    return "incompatible";
  }
  return driven ? "driven" : "idle";
}

interface JackProps {
  readonly nodeId: string;
  readonly port: string;
  readonly type: PortType;
  readonly dir: JackDirection;
  readonly required: boolean;
  readonly state: JackState;
  readonly onPointerDown: NodeCardProps["onJackPointerDown"];
  readonly onActivate: NodeCardProps["onJackActivate"];
}

function Jack({ nodeId, port, type, dir, required, state, onPointerDown, onActivate }: JackProps) {
  const endpoint = `${nodeId}.${port}`;
  const label =
    dir === "out"
      ? `${endpoint} output (${PORT_LABELS[type]}). Drag to an input to patch.`
      : `${endpoint} input (${PORT_LABELS[type]})${state === "driven" ? ", patched. Click to pull the cable." : required ? ", required." : "."}`;
  return (
    <li className="nc__port" data-dir={dir}>
      <button
        type="button"
        className="nc__jack"
        data-endpoint={endpoint}
        data-dir={dir}
        data-state={state}
        data-required={required && state === "idle" ? "true" : undefined}
        style={{ "--jack": PORT_COLORS[type] } as CSSProperties}
        aria-label={label}
        title={label}
        onPointerDown={(e) => onPointerDown(e, endpoint, dir)}
        onClick={(e: ReactMouseEvent<HTMLButtonElement>) => {
          // Pointer gestures are handled on pointerdown; this is keyboard only.
          if (e.detail === 0) onActivate(endpoint, dir);
        }}
      >
        <span className="nc__jack-socket" aria-hidden="true" />
      </button>
      <span className="nc__pname">{port}</span>
      <span className="nc__ptype" data-type={type}>
        {PORT_LABELS[type]}
      </span>
    </li>
  );
}

// ---------------------------------------------------------------------------
// Card
// ---------------------------------------------------------------------------

function NodeCardImpl(props: NodeCardProps) {
  const { node, def, index, position, selected, dirty, bypassed, canBypass, diagnostics, driven, wire, inkCount, rejected } = props;
  const { onHeaderPointerDown, onJackPointerDown, onJackActivate, onParamChange, onParamCommit, onToggleBypass, onRemove, cardRef } = props;
  const nodeId = node.id;
  const isOutput = node.type === OUTPUT_NODE_TYPE;
  const entry = getCatalogEntry(node.type);
  const code = isOutput ? "OUT" : (entry?.code ?? "??");
  const errors = diagnostics.filter((d) => d.severity === "error");
  const firstDiag = errors[0] ?? diagnostics[0];

  const setRef = useCallback((el: HTMLElement | null) => cardRef(nodeId, el), [cardRef, nodeId]);
  const set = useCallback((key: string, value: unknown) => onParamChange(nodeId, key, value), [onParamChange, nodeId]);
  const setNow = useCallback(
    (key: string, value: unknown) => {
      onParamChange(nodeId, key, value);
      onParamCommit();
    },
    [onParamChange, onParamCommit, nodeId],
  );

  const inputs = Object.entries(def?.inputs ?? {});
  const outputs = Object.entries(def?.outputs ?? {});
  const outType = outputs[0]?.[1].type;

  return (
    <article
      ref={setRef}
      className="nc"
      data-node-id={nodeId}
      data-selected={selected}
      data-bypassed={bypassed}
      data-error={errors.length > 0}
      data-warning={errors.length === 0 && diagnostics.length > 0}
      style={{ width: NODE_WIDTH, transform: `translate3d(${position.x}px, ${position.y}px, 0)` }}
      aria-label={`${node.type} node ${nodeId}${bypassed ? ", bypassed" : ""}${errors.length > 0 ? `, ${errors.length} error` : ""}`}
    >
      <header className="nc__head" onPointerDown={(e) => onHeaderPointerDown(e, nodeId)} title="Drag to move · click to select">
        <span className="nc__stamp" aria-hidden="true">
          <span className="nc__idx">{String(index).padStart(2, "0")}</span>
          <span className="nc__code">{code}</span>
        </span>
        <span className="nc__ident">
          <span className="nc__id">{nodeId}</span>
          <span className="nc__type">{node.type}</span>
        </span>
        <span className="hw-led nc__led" data-state={dirty ? "live" : "idle"} title={dirty ? "Dirty: re-rendered on the last edit" : "Clean"} />
        {canBypass ? (
          <button
            type="button"
            className="nc__byp"
            aria-pressed={bypassed}
            aria-label={`Bypass ${nodeId}`}
            title="Bypass: splice this node out of the render, keep its cables"
            onClick={() => onToggleBypass(nodeId)}
          >
            <span className="nc__byp-led" aria-hidden="true" />
            BYP
          </button>
        ) : null}
        {!isOutput ? (
          <button type="button" className="nc__x" aria-label={`Remove ${nodeId}`} title="Remove node" onClick={() => onRemove(nodeId)}>
            ×
          </button>
        ) : null}
      </header>

      {firstDiag !== undefined ? (
        <p className="nc__diag" data-severity={firstDiag.severity} title={diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n")} role="note">
          <span className="nc__diag-code">{firstDiag.code}</span>
          {diagnostics.length > 1 ? <span className="nc__diag-more">+{diagnostics.length - 1}</span> : null}
        </p>
      ) : null}

      {inputs.length > 0 || outputs.length > 0 ? (
        <div className="nc__ports">
          <ul className="nc__col nc__col--in" aria-label="Inputs">
            {inputs.map(([port, pdef]) => {
              const ep = `${nodeId}.${port}`;
              return (
                <Jack
                  key={port}
                  nodeId={nodeId}
                  port={port}
                  type={pdef.type}
                  dir="in"
                  required={pdef.required === true}
                  state={jackState(ep, "in", driven.has(ep), wire, rejected)}
                  onPointerDown={onJackPointerDown}
                  onActivate={onJackActivate}
                />
              );
            })}
          </ul>
          <ul className="nc__col nc__col--out" aria-label="Outputs">
            {outputs.map(([port, pdef]) => (
              <Jack
                key={port}
                nodeId={nodeId}
                port={port}
                type={pdef.type}
                dir="out"
                required={false}
                state={jackState(`${nodeId}.${port}`, "out", false, wire, rejected)}
                onPointerDown={onJackPointerDown}
                onActivate={onJackActivate}
              />
            ))}
          </ul>
        </div>
      ) : null}

      <CardControls node={node} inkCount={inkCount} set={set} setNow={setNow} commit={onParamCommit} />

      <footer className="nc__foot">
        <MiniHistogram node={node} width={132} height={20} label={`${nodeId} ${node.type}`} className="nc__histo" />
        <span className="nc__kernel hw-mono" title={def?.kernel ?? "CPU value node"}>
          {def === undefined ? "UNKNOWN" : (def.kernel ?? "CPU")}
        </span>
        {outType !== undefined ? <span className="nc__out-tag" style={{ "--jack": PORT_COLORS[outType] } as CSSProperties} aria-hidden="true" /> : null}
      </footer>
    </article>
  );
}

export const NodeCard = memo(NodeCardImpl);
