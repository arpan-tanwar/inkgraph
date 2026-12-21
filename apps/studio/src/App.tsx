/**
 * INKGRAPH studio: the pocket-press workstation.
 *
 *   TelemetryBar     sticky hardware strip: status LED, GEN/MODE/RENDER_MS/FPS/FBO/CACHE/FMT, switches,
 *                    and the workbench row (DARKROOM | SPLIT | PATCHBAY, UNDO / REDO, SFX)
 *   DarkroomViewport WebGL2 press output, split-wipe loupe, zoom, drop-to-upload, OKLab pixel probe
 *   QuickPatchDeck   plate + preset selectors, live controls (PATCH), compiled passes (PLAN)
 *   PatchbayCanvas   the node board: tactile NodeCards, catenary patch cables, add / wire / bypass
 *
 * State flows one way. The editor snapshot `{ doc, positions, bypassedIds }`
 * lives in an undo history (`HistoryState<EditorSnapshot>`); continuous
 * gestures (knob turns, node drags) coalesce into one undo step until the
 * control reports the gesture ended. The compiler sees the document with
 * every bypassed node spliced out (`applyBypassedNodes`), so a bypass drops
 * the pass from the GPU plan while the editor graph keeps its cables. A
 * `DirtyTracker` diffs each new plan's content keys (GEN + DIRTY) and the
 * viewport renders the newest plan once per animation frame.
 */
import { DirtyTracker, compileGraph, type ExecutionPlan, type GraphDocument } from "@inkgraph/graph-core";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { DarkroomViewport, type DarkroomHandle, type ViewportStatus } from "./components/DarkroomViewport";
import { PatchbayCanvas } from "./components/PatchbayCanvas";
import { QuickPatchDeck } from "./components/QuickPatchDeck";
import { TelemetryBar, type WorkspaceView } from "./components/TelemetryBar";
import { downloadBlob, downloadText, serializeGraphDocument } from "./lib/export";
import { FoleyEngine, type FoleySound } from "./lib/foley";
import { autoLayoutGraph, type LayoutMap, type NodePosition } from "./lib/graph-layout";
import {
  addNode,
  applyBypassedNodes,
  canBypassNode,
  connectPorts,
  disconnectEdge,
  removeNode,
  updateNodeParam,
} from "./lib/graph-ops";
import {
  canRedo,
  canUndo,
  createHistory,
  pushHistory,
  redoHistory,
  replacePresent,
  undoHistory,
  type HistoryState,
  type PushOptions,
} from "./lib/history";
import { ImageSourceStore, decodeImageFile, imageSourceUri, withImageSource } from "./lib/image-sources";
import {
  DEFAULT_PRESET_ID,
  PRESETS,
  applyControlUpdate,
  getPreset,
  withSamplePlate,
  type ControlId,
  type ControlValue,
  type PresetId,
} from "./lib/presets";
import { DEFAULT_SAMPLE_PLATE_ID, getSamplePlateInfo, type SamplePlateId } from "./lib/sample-plates";
import type { FrameTelemetry, PressStatus, RenderMode } from "./lib/telemetry";

type PlateSource =
  | { readonly kind: "plate"; readonly id: SamplePlateId }
  | { readonly kind: "upload"; readonly uri: string; readonly name: string; readonly width: number; readonly height: number };

function buildDocument(presetId: PresetId, source: PlateSource): GraphDocument {
  const preset = getPreset(presetId);
  return source.kind === "plate"
    ? withSamplePlate(preset.document, getSamplePlateInfo(source.id))
    : withImageSource(preset.document, source.uri, source.width, source.height);
}

/** One undoable state of the editor. */
export interface EditorSnapshot {
  readonly doc: GraphDocument;
  readonly positions: LayoutMap;
  readonly bypassedIds: readonly string[];
}

function freshSnapshot(doc: GraphDocument, heights?: Readonly<Record<string, number>>): EditorSnapshot {
  return { doc, positions: autoLayoutGraph(doc, heights === undefined ? {} : { heights }), bypassedIds: [] };
}

/** Apply `f` to the document of every snapshot (plate swaps are not undo steps). */
function mapHistoryDocs(h: HistoryState<EditorSnapshot>, f: (doc: GraphDocument) => GraphDocument): HistoryState<EditorSnapshot> {
  const map = (s: EditorSnapshot): EditorSnapshot => ({ ...s, doc: f(s.doc) });
  return { ...h, past: h.past.map(map), present: map(h.present), future: h.future.map(map) };
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || target.closest("input, textarea, select") !== null;
}

/** Explicitly ended gestures (knob, drag) may coalesce across pauses up to this long. */
const GESTURE_COALESCE_MS = 60_000;

interface DirtyState {
  readonly generation: number;
  readonly dirtyNodes: ReadonlySet<string>;
}

const FPS_WINDOW_MS = 1000;

export function App() {
  const storeRef = useRef<ImageSourceStore | null>(null);
  storeRef.current ??= new ImageSourceStore();
  const store = storeRef.current;

  const trackerRef = useRef<DirtyTracker | null>(null);
  trackerRef.current ??= new DirtyTracker();

  const viewportRef = useRef<DarkroomHandle>(null);

  const [presetId, setPresetId] = useState<PresetId>(DEFAULT_PRESET_ID);
  const [source, setSource] = useState<PlateSource>({ kind: "plate", id: DEFAULT_SAMPLE_PLATE_ID });
  const [history, setHistory] = useState<HistoryState<EditorSnapshot>>(() =>
    createHistory(freshSnapshot(buildDocument(DEFAULT_PRESET_ID, { kind: "plate", id: DEFAULT_SAMPLE_PLATE_ID }))),
  );
  const historyRef = useRef(history);
  historyRef.current = history;
  const { doc, positions, bypassedIds } = history.present;
  const [view, setView] = useState<WorkspaceView>("split");
  const [fitToken, setFitToken] = useState(0);
  const [sfx, setSfx] = useState(false);
  const [mode, setMode] = useState<RenderMode>("full");
  const [bypass, setBypass] = useState(false);
  const [frame, setFrame] = useState<FrameTelemetry | null>(null);
  const [fps, setFps] = useState(0);
  const [viewport, setViewport] = useState<{ status: ViewportStatus; detail: string | null }>({ status: "booting", detail: null });
  const [dirty, setDirty] = useState<DirtyState>({ generation: 0, dirtyNodes: new Set() });
  const [uploadError, setUploadError] = useState<string | null>(null);

  // --- Compile + dirty tracking ---------------------------------------------

  // The editor graph keeps bypassed nodes and their cables; the compiler never sees them.
  const compileDoc = useMemo(() => applyBypassedNodes(doc, bypassedIds), [doc, bypassedIds]);
  const compiled = useMemo(() => compileGraph(compileDoc), [compileDoc]);
  const plan: ExecutionPlan | null = compiled.ok ? compiled.plan : null;

  const lastTrackedRef = useRef<ExecutionPlan | null>(null);
  useEffect(() => {
    // Guarded by identity so StrictMode's double effect run never commits a plan twice.
    if (plan === null || plan === lastTrackedRef.current || trackerRef.current === null) return;
    lastTrackedRef.current = plan;
    const update = trackerRef.current.update(plan);
    setDirty({ generation: update.generation, dirtyNodes: new Set(update.dirtyNodes) });
  }, [plan]);

  // --- FPS ------------------------------------------------------------------

  const frameTimesRef = useRef<number[]>([]);
  const onFrame = useCallback((t: FrameTelemetry) => {
    frameTimesRef.current.push(performance.now());
    setFrame(t);
  }, []);
  useEffect(() => {
    const id = window.setInterval(() => {
      const now = performance.now();
      const times = frameTimesRef.current.filter((t) => now - t <= FPS_WINDOW_MS);
      frameTimesRef.current = times;
      setFps((prev) => (prev === times.length ? prev : times.length));
    }, 250);
    return () => window.clearInterval(id);
  }, []);

  const onStatus = useCallback((status: ViewportStatus, detail: string | null) => {
    setViewport((prev) => (prev.status === status && prev.detail === detail ? prev : { status, detail }));
  }, []);

  // --- History --------------------------------------------------------------

  /** Bumped when a knob turn / node drag ends, so the next gesture opens a new undo step. */
  const gestureSeq = useRef(0);
  /** True until the patchbay has measured every card of a fresh document (then: measured auto-layout). */
  const needsMeasuredLayout = useRef(true);
  const lastHeights = useRef<Readonly<Record<string, number>>>({});

  const commit = useCallback((update: (s: EditorSnapshot) => EditorSnapshot, coalesceKey?: string, gesture = false) => {
    setHistory((h) => {
      const next = update(h.present);
      if (next === h.present) return h;
      const options: PushOptions =
        coalesceKey === undefined ? {} : gesture ? { coalesceKey, coalesceMs: GESTURE_COALESCE_MS } : { coalesceKey };
      return pushHistory(h, next, options);
    });
  }, []);

  const withDoc = (s: EditorSnapshot, next: GraphDocument): EditorSnapshot => (next === s.doc ? s : { ...s, doc: next });

  const onGestureEnd = useCallback(() => {
    gestureSeq.current += 1;
  }, []);

  const onUndo = useCallback(() => {
    gestureSeq.current += 1;
    setHistory(undoHistory);
  }, []);
  const onRedo = useCallback(() => {
    gestureSeq.current += 1;
    setHistory(redoHistory);
  }, []);

  // --- Foley ----------------------------------------------------------------

  const foleyRef = useRef<FoleyEngine | null>(null);
  useEffect(
    () => () => {
      foleyRef.current?.dispose();
      foleyRef.current = null;
    },
    [],
  );
  const playFoley = useCallback((sound: FoleySound) => {
    foleyRef.current?.play(sound);
  }, []);
  const onToggleSfx = useCallback(() => {
    foleyRef.current ??= new FoleyEngine();
    const next = !foleyRef.current.isEnabled();
    foleyRef.current.setEnabled(next);
    if (next) foleyRef.current.play("switchClick");
    setSfx(next);
  }, []);

  // Global undo / redo keys (never while typing into a field).
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey || isTypingTarget(e.target)) return;
      const key = e.key.toLowerCase();
      if (key === "z" && !e.shiftKey) {
        e.preventDefault();
        onUndo();
        playFoley("switchClick");
      } else if ((key === "z" && e.shiftKey) || (key === "y" && e.ctrlKey && !e.metaKey)) {
        e.preventDefault();
        onRedo();
        playFoley("switchClick");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onUndo, onRedo, playFoley]);

  // --- Edits ----------------------------------------------------------------

  const onControlChange = useCallback(
    (id: ControlId, value: ControlValue) => {
      commit((s) => {
        try {
          return withDoc(s, applyControlUpdate(s.doc, id, value));
        } catch {
          return s; // out-of-kind UI value: ignore rather than corrupt the document
        }
      }, `ctl:${id}`);
    },
    [commit],
  );

  const onParamChange = useCallback(
    (nodeId: string, key: string, value: unknown) => {
      commit((s) => withDoc(s, updateNodeParam(s.doc, nodeId, key, value)), `param:${nodeId}.${key}:${gestureSeq.current}`, true);
    },
    [commit],
  );

  const onMoveNode = useCallback(
    (nodeId: string, position: NodePosition) => {
      commit(
        (s) => {
          const old = s.positions[nodeId];
          if (old !== undefined && old.x === position.x && old.y === position.y) return s;
          return { ...s, positions: { ...s.positions, [nodeId]: position } };
        },
        `move:${nodeId}:${gestureSeq.current}`,
        true,
      );
    },
    [commit],
  );

  const onAddNode = useCallback(
    (nodeType: string, position: NodePosition): string | null => {
      let added: { doc: GraphDocument; nodeId: string };
      try {
        added = addNode(historyRef.current.present.doc, nodeType);
      } catch {
        return null;
      }
      gestureSeq.current += 1;
      commit((s) => ({ ...s, doc: added.doc, positions: { ...s.positions, [added.nodeId]: position } }));
      return added.nodeId;
    },
    [commit],
  );

  const onRemoveNode = useCallback(
    (nodeId: string) => {
      commit((s) => {
        const next = removeNode(s.doc, nodeId);
        if (next === s.doc) return s;
        const { [nodeId]: _gone, ...positionsLeft } = s.positions;
        return { doc: next, positions: positionsLeft, bypassedIds: s.bypassedIds.filter((id) => id !== nodeId) };
      });
    },
    [commit],
  );

  const onConnect = useCallback(
    (from: string, to: string): boolean => {
      if (!connectPorts(historyRef.current.present.doc, from, to).ok) return false;
      commit((s) => {
        const r = connectPorts(s.doc, from, to);
        return r.ok ? withDoc(s, r.doc) : s;
      });
      return true;
    },
    [commit],
  );

  const onDisconnect = useCallback((to: string) => commit((s) => withDoc(s, disconnectEdge(s.doc, to))), [commit]);

  const onRepatch = useCallback(
    (cut: string, from: string, to: string): boolean => {
      if (!connectPorts(disconnectEdge(historyRef.current.present.doc, cut), from, to).ok) return false;
      commit((s) => {
        const r = connectPorts(disconnectEdge(s.doc, cut), from, to);
        return r.ok ? withDoc(s, r.doc) : s;
      });
      return true;
    },
    [commit],
  );

  const onToggleNodeBypass = useCallback(
    (nodeId: string) => {
      commit((s) => {
        if (canBypassNode(s.doc, nodeId) === null) return s;
        const on = s.bypassedIds.includes(nodeId);
        return { ...s, bypassedIds: on ? s.bypassedIds.filter((id) => id !== nodeId) : [...s.bypassedIds, nodeId] };
      });
    },
    [commit],
  );

  const onAutoLayout = useCallback(
    (heights: Readonly<Record<string, number>>) => {
      gestureSeq.current += 1;
      commit((s) => ({ ...s, positions: autoLayoutGraph(s.doc, { heights }) }));
    },
    [commit],
  );

  const onMeasured = useCallback((heights: Readonly<Record<string, number>>) => {
    lastHeights.current = heights;
    if (!needsMeasuredLayout.current) return;
    const present = historyRef.current.present;
    if (present.doc.nodes.length === 0 || !present.doc.nodes.every((n) => heights[n.id] !== undefined)) return;
    needsMeasuredLayout.current = false;
    // Swap the estimated layout for one built from real card heights: not an undo step.
    setHistory((h) => replacePresent(h, { ...h.present, positions: autoLayoutGraph(h.present.doc, { heights }) }));
    setFitToken((t) => t + 1);
  }, []);

  const onSelectPreset = useCallback(
    (id: PresetId) => {
      setPresetId(id);
      gestureSeq.current += 1;
      needsMeasuredLayout.current = true;
      setHistory(createHistory(freshSnapshot(buildDocument(id, source))));
      setFitToken((t) => t + 1);
    },
    [source],
  );

  const onSelectPlate = useCallback((id: SamplePlateId) => {
    const next: PlateSource = { kind: "plate", id };
    setSource(next);
    setUploadError(null);
    // Keep the current patch (and its history): only the ImageSource URI and canvas change.
    setHistory((h) => mapHistoryDocs(h, (d) => withSamplePlate(d, getSamplePlateInfo(id))));
  }, []);

  const onReset = useCallback(() => {
    gestureSeq.current += 1;
    commit(() => freshSnapshot(buildDocument(presetId, source), lastHeights.current));
    setFitToken((t) => t + 1);
  }, [commit, presetId, source]);

  const onUploadFile = useCallback(
    (file: File) => {
      setUploadError(null);
      decodeImageFile(file)
        .then((image) => {
          const entry = store.addUpload(file.name, image);
          const next: PlateSource = { kind: "upload", uri: entry.uri, name: file.name, width: entry.width, height: entry.height };
          setSource(next);
          setHistory((h) => mapHistoryDocs(h, (d) => withImageSource(d, entry.uri, entry.width, entry.height)));
        })
        .catch((error: unknown) => {
          setUploadError(`UPLOAD FAILED: ${error instanceof Error ? error.message : String(error)}`);
        });
    },
    [store],
  );

  const onSetView = useCallback((next: WorkspaceView) => {
    setView(next);
    setFitToken((t) => t + 1);
  }, []);

  // --- Switches -------------------------------------------------------------

  const onToggleMode = useCallback(() => setMode((m) => (m === "full" ? "tiled" : "full")), []);
  const onToggleBypass = useCallback(() => setBypass((b) => !b), []);

  const onExportJson = useCallback(() => {
    downloadText(serializeGraphDocument(doc), `inkgraph-${presetId}.inkgraph.json`, "application/json");
  }, [doc, presetId]);

  const onExportPng = useCallback(() => {
    const handle = viewportRef.current;
    if (handle === null) return;
    void handle.capturePng().then((blob) => {
      if (blob !== null) downloadBlob(blob, `inkgraph-${presetId}-gen${String(dirty.generation).padStart(4, "0")}.png`);
    });
  }, [presetId, dirty.generation]);

  // --- Derived --------------------------------------------------------------

  const status: PressStatus =
    viewport.status === "error" || viewport.status === "lost" ? viewport.status : bypass ? "bypass" : viewport.status;
  const sourceUri = imageSourceUri(doc);
  const sourceLabel = source.kind === "plate" ? getSamplePlateInfo(source.id).label : `UPLOAD // ${source.name}`;

  return (
    <div className="studio">
      <TelemetryBar
        status={status}
        statusDetail={viewport.detail}
        generation={dirty.generation}
        mode={mode}
        bypass={bypass}
        fps={fps}
        frame={frame}
        canExport={frame !== null && viewport.status === "live"}
        onToggleMode={onToggleMode}
        onToggleBypass={onToggleBypass}
        onExportJson={onExportJson}
        onExportPng={onExportPng}
        view={view}
        onSetView={onSetView}
        canUndo={canUndo(history)}
        canRedo={canRedo(history)}
        historyDepth={[history.past.length, history.future.length]}
        onUndo={onUndo}
        onRedo={onRedo}
        sfx={sfx}
        onToggleSfx={onToggleSfx}
      />
      <main className="studio__main" data-view={view}>
        <DarkroomViewport
          plan={plan}
          sources={store}
          sourceUri={sourceUri}
          sourceLabel={sourceLabel}
          mode={mode}
          bypass={bypass}
          onFrame={onFrame}
          onStatus={onStatus}
          onUploadFile={onUploadFile}
          handleRef={viewportRef}
        />
        <QuickPatchDeck
          presets={PRESETS}
          presetId={presetId}
          plateId={source.kind === "plate" ? source.id : null}
          uploadName={source.kind === "upload" ? source.name : null}
          uploadError={uploadError}
          doc={doc}
          plan={plan}
          diagnostics={compiled.diagnostics}
          dirtyNodes={dirty.dirtyNodes}
          generation={dirty.generation}
          onSelectPreset={onSelectPreset}
          onSelectPlate={onSelectPlate}
          onUploadFile={onUploadFile}
          onControlChange={onControlChange}
          onReset={onReset}
        />
        {view !== "darkroom" ? (
          <PatchbayCanvas
            doc={doc}
            positions={positions}
            bypassedIds={bypassedIds}
            diagnostics={compiled.diagnostics}
            dirtyNodes={dirty.dirtyNodes}
            generation={dirty.generation}
            fitToken={fitToken}
            onMoveNode={onMoveNode}
            onGestureEnd={onGestureEnd}
            onAddNode={onAddNode}
            onRemoveNode={onRemoveNode}
            onConnect={onConnect}
            onDisconnect={onDisconnect}
            onRepatch={onRepatch}
            onParamChange={onParamChange}
            onToggleBypass={onToggleNodeBypass}
            onAutoLayout={onAutoLayout}
            onMeasured={onMeasured}
            playFoley={playFoley}
          />
        ) : null}
      </main>
    </div>
  );
}
