/**
 * INKGRAPH studio, Stage 2: the pocket-press workstation.
 *
 *   TelemetryBar     sticky hardware strip: status LED, GEN/MODE/RENDER_MS/FPS/FBO/CACHE/FMT, switches
 *   DarkroomViewport WebGL2 press output, split-wipe loupe, zoom, drop-to-upload, OKLab pixel probe
 *   QuickPatchDeck   plate + preset selectors, live controls (PATCH), compiled passes (PLAN)
 *
 * State flows one way: the graph document is the single source of truth.
 * Every edit produces a new document (`applyControlUpdate`), which compiles
 * to a plan; a `DirtyTracker` held in a ref diffs each new plan's content
 * keys against the previous one (GEN + DIRTY), and the viewport renders the
 * newest plan once per animation frame.
 */
import { DirtyTracker, compileGraph, type ExecutionPlan, type GraphDocument } from "@inkgraph/graph-core";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { DarkroomViewport, type DarkroomHandle, type ViewportStatus } from "./components/DarkroomViewport";
import { QuickPatchDeck } from "./components/QuickPatchDeck";
import { TelemetryBar } from "./components/TelemetryBar";
import { downloadBlob, downloadText, serializeGraphDocument } from "./lib/export";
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
  const [doc, setDoc] = useState<GraphDocument>(() => buildDocument(DEFAULT_PRESET_ID, { kind: "plate", id: DEFAULT_SAMPLE_PLATE_ID }));
  const [mode, setMode] = useState<RenderMode>("full");
  const [bypass, setBypass] = useState(false);
  const [frame, setFrame] = useState<FrameTelemetry | null>(null);
  const [fps, setFps] = useState(0);
  const [viewport, setViewport] = useState<{ status: ViewportStatus; detail: string | null }>({ status: "booting", detail: null });
  const [dirty, setDirty] = useState<DirtyState>({ generation: 0, dirtyNodes: new Set() });
  const [uploadError, setUploadError] = useState<string | null>(null);

  // --- Compile + dirty tracking ---------------------------------------------

  const compiled = useMemo(() => compileGraph(doc), [doc]);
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

  // --- Edits ----------------------------------------------------------------

  const onControlChange = useCallback((id: ControlId, value: ControlValue) => {
    setDoc((prev) => {
      try {
        return applyControlUpdate(prev, id, value);
      } catch {
        return prev; // out-of-kind UI value: ignore rather than corrupt the document
      }
    });
  }, []);

  const onSelectPreset = useCallback(
    (id: PresetId) => {
      setPresetId(id);
      setDoc(buildDocument(id, source));
    },
    [source],
  );

  const onSelectPlate = useCallback(
    (id: SamplePlateId) => {
      const next: PlateSource = { kind: "plate", id };
      setSource(next);
      setUploadError(null);
      // Keep the current patch: only the ImageSource URI and canvas change.
      setDoc((prev) => withSamplePlate(prev, getSamplePlateInfo(id)));
    },
    [],
  );

  const onReset = useCallback(() => setDoc(buildDocument(presetId, source)), [presetId, source]);

  const onUploadFile = useCallback(
    (file: File) => {
      setUploadError(null);
      decodeImageFile(file)
        .then((image) => {
          const entry = store.addUpload(file.name, image);
          const next: PlateSource = { kind: "upload", uri: entry.uri, name: file.name, width: entry.width, height: entry.height };
          setSource(next);
          setDoc((prev) => withImageSource(prev, entry.uri, entry.width, entry.height));
        })
        .catch((error: unknown) => {
          setUploadError(`UPLOAD FAILED: ${error instanceof Error ? error.message : String(error)}`);
        });
    },
    [store],
  );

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
      />
      <main className="studio__main">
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
      </main>
    </div>
  );
}
