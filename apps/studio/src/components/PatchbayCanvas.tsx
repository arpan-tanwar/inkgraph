/**
 * PatchbayCanvas: the bespoke node board (SVG cables + HTML cards, no graph
 * library).
 *
 *   board    archival paper with a 24 px registration-crosshair grid that
 *            pans and zooms with the world (screen = world * zoom + pan)
 *   toolbar  + ADD NODE (grouped catalog popover), AUTO LAYOUT, FIT, zoom
 *            readout and a node / cable / diagnostics badge
 *   cables   catenary Bézier patch cables between measured jack centers,
 *            cased in ink, colored by source port type; dirty cables march,
 *            E_CYCLE cables turn vermilion, a click pulls the cable
 *   wiring   drag (or click, then click) from an output jack; compatible
 *            inputs ring, incompatible ones dim; drop to patch. Dragging a
 *            patched input lifts its cable for re-patching
 *   gestures pan on the paper (or middle button, or Space + drag), wheel to
 *            zoom around the cursor, drag card headers to move (12 px snap)
 *
 * Jack anchors are measured from the DOM (offset chain inside each card,
 * zoom-independent) on every structural change and whenever a card resizes,
 * so cables always land dead-center on their jacks.
 */
import {
  NODE_REGISTRY,
  OUTPUT_NODE_TYPE,
  parseEndpoint,
  type Diagnostic,
  type GraphDocument,
  type GraphEdge,
  type PortType,
} from "@inkgraph/graph-core";
import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";

import type { FoleySound } from "../lib/foley";
import { autoLayoutGraph, snapToGrid, type LayoutMap, type NodePosition } from "../lib/graph-layout";
import { PORT_COLORS, PORT_LABELS, canBypassNode, computeCablePath } from "../lib/graph-ops";
import {
  NODE_SNAP,
  PATCHBAY_GRID,
  ZOOM_STEP,
  compatibleInputs,
  cycleEdgeKeys,
  diagnosticsByNode,
  dirtyEdgeKeys,
  drivenInputs,
  edgeKey,
  fitViewToBoxes,
  groupCatalog,
  nodeBoxes,
  paletteInkCount,
  placementAtViewportCenter,
  screenToWorld,
  zoomAround,
  type ViewTransform,
} from "../lib/patchbay";
import { NodeCard, type JackDirection, type WireHint } from "./NodeCard";

export interface PatchbayCanvasProps {
  readonly doc: GraphDocument;
  readonly positions: LayoutMap;
  readonly bypassedIds: readonly string[];
  readonly diagnostics: readonly Diagnostic[];
  readonly dirtyNodes: ReadonlySet<string>;
  readonly generation: number;
  /** Bump to re-frame the whole graph once cards are measured. */
  readonly fitToken: number;
  readonly onMoveNode: (nodeId: string, position: NodePosition) => void;
  /** A move / knob gesture ended: close its undo step. */
  readonly onGestureEnd: () => void;
  /** Returns the new node's id, or null if it could not be added. */
  readonly onAddNode: (nodeType: string, position: NodePosition) => string | null;
  readonly onRemoveNode: (nodeId: string) => void;
  readonly onConnect: (from: string, to: string) => boolean;
  readonly onDisconnect: (to: string) => void;
  /** Move the cable plugged into `cut` so it runs `from → to` (one undo step). */
  readonly onRepatch: (cut: string, from: string, to: string) => boolean;
  readonly onParamChange: (nodeId: string, key: string, value: unknown) => void;
  readonly onToggleBypass: (nodeId: string) => void;
  readonly onAutoLayout: (heights: Readonly<Record<string, number>>) => void;
  /** Measured card heights (reported whenever they change). */
  readonly onMeasured: (heights: Readonly<Record<string, number>>) => void;
  readonly playFoley: (sound: FoleySound) => void;
}

interface Point {
  readonly x: number;
  readonly y: number;
}

interface Geometry {
  /** Jack centers relative to their card's top-left, keyed `in:node.port` / `out:node.port`. */
  readonly anchors: Readonly<Record<string, Point>>;
  readonly heights: Readonly<Record<string, number>>;
}

interface WireGesture {
  readonly from: string;
  readonly type: PortType;
  readonly compatible: ReadonlySet<string>;
  readonly lifted: string | null;
  readonly pointerId: number;
  readonly startX: number;
  readonly startY: number;
  moved: boolean;
  sticky: boolean;
  hover: string | null;
}

const EMPTY_DIAGS: readonly Diagnostic[] = [];
const DRAG_SLOP_PX = 4;
const FIT_PADDING = 24;

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || target.closest("input, textarea, select") !== null;
}

/** Jack center relative to `card`'s border box, walking the offset chain (ignores CSS transforms, so zoom-independent). */
function localCenter(el: HTMLElement, card: HTMLElement): Point | null {
  let x = el.offsetWidth / 2;
  let y = el.offsetHeight / 2;
  let node: HTMLElement | null = el;
  while (node !== null && node !== card) {
    const parent = node.offsetParent as HTMLElement | null;
    if (parent === null) return null;
    x += node.offsetLeft + parent.clientLeft;
    y += node.offsetTop + parent.clientTop;
    node = parent;
  }
  return node === card ? { x, y } : null;
}

function sameGeometry(a: Geometry, b: Geometry): boolean {
  const ka = Object.keys(a.anchors);
  const kb = Object.keys(b.anchors);
  if (ka.length !== kb.length || Object.keys(a.heights).length !== Object.keys(b.heights).length) return false;
  for (const k of ka) {
    const p = a.anchors[k];
    const q = b.anchors[k];
    if (p === undefined || q === undefined || p.x !== q.x || p.y !== q.y) return false;
  }
  for (const [k, h] of Object.entries(a.heights)) if (b.heights[k] !== h) return false;
  return true;
}

function portTypeOf(doc: GraphDocument, endpoint: string, dir: JackDirection): PortType | null {
  const ep = parseEndpoint(endpoint);
  if (ep === null) return null;
  const node = doc.nodes.find((n) => n.id === ep.node);
  const def = node === undefined ? undefined : NODE_REGISTRY.get(node.type);
  const port = dir === "out" ? def?.outputs[ep.port] : def?.inputs[ep.port];
  return port?.type ?? null;
}

// ---------------------------------------------------------------------------
// Add-node popover
// ---------------------------------------------------------------------------

const CATALOG_GROUPS = groupCatalog();

function AddNodeMenu({ onPick, onClose }: { readonly onPick: (type: string) => void; readonly onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const first = ref.current?.querySelector<HTMLButtonElement>("button");
    first?.focus();
    const onDown = (e: PointerEvent): void => {
      const t = e.target as Element | null;
      if (ref.current !== null && t !== null && !ref.current.contains(t) && t.closest("[data-addnode-toggle]") === null) onClose();
    };
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown, true);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div ref={ref} className="pb-menu" role="menu" aria-label="Add node">
      {CATALOG_GROUPS.map(({ group, entries }) => (
        <div key={group.id} className="pb-menu__group" role="group" aria-label={group.label}>
          <h3 className="pb-menu__title hw-label">{group.label}</h3>
          {entries.map((e) => (
            <button key={e.type} type="button" role="menuitem" className="pb-menu__item" onClick={() => onPick(e.type)}>
              <span className="pb-menu__code">{e.code}</span>
              <span className="pb-menu__text">
                <span className="pb-menu__name">{e.title}</span>
                <span className="pb-menu__desc">{e.description}</span>
              </span>
            </button>
          ))}
        </div>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Board
// ---------------------------------------------------------------------------

function PatchbayCanvasImpl(props: PatchbayCanvasProps) {
  const { doc, positions, bypassedIds, diagnostics, dirtyNodes, generation, fitToken } = props;

  // Latest props for stable callbacks and window listeners.
  const latest = useRef(props);
  latest.current = props;

  const viewportRef = useRef<HTMLDivElement>(null);
  const cardEls = useRef(new Map<string, HTMLElement>());
  const [view, setView] = useState<ViewTransform>({ panX: 24, panY: 24, zoom: 0.75 });
  const viewRef = useRef(view);
  viewRef.current = view;
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [geo, setGeo] = useState<Geometry>({ anchors: {}, heights: {} });
  const geoRef = useRef(geo);
  geoRef.current = geo;
  const [selected, setSelected] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [wire, setWire] = useState<WireGesture | null>(null);
  const wireRef = useRef<WireGesture | null>(null);
  const [cursor, setCursor] = useState<Point | null>(null);
  const [rejected, setRejected] = useState<string | null>(null);
  const [panning, setPanning] = useState(false);
  const spaceHeld = useRef(false);
  const pendingFit = useRef(true);

  // --- Derived document facts ------------------------------------------------

  const fallbackLayout = useMemo(() => autoLayoutGraph(doc), [doc]);
  const resolved = useMemo(() => {
    const out: Record<string, NodePosition> = {};
    for (const n of doc.nodes) {
      const p = positions[n.id] ?? fallbackLayout[n.id];
      if (p !== undefined) out[n.id] = p;
    }
    return out as LayoutMap;
  }, [doc, positions, fallbackLayout]);

  const resolvedRef = useRef(resolved);
  resolvedRef.current = resolved;

  const bypassed = useMemo(() => new Set(bypassedIds), [bypassedIds]);
  const bypassable = useMemo(() => new Set(doc.nodes.filter((n) => canBypassNode(doc, n.id) !== null).map((n) => n.id)), [doc]);
  const driven = useMemo(() => drivenInputs(doc), [doc]);
  const diagByNode = useMemo(() => diagnosticsByNode(diagnostics), [diagnostics]);
  const cycleKeys = useMemo(() => cycleEdgeKeys(diagnostics), [diagnostics]);
  const dirtyKeys = useMemo(() => dirtyEdgeKeys(doc, dirtyNodes), [doc, dirtyNodes]);
  const inkCounts = useMemo(() => {
    const m = new Map<string, number | null>();
    for (const n of doc.nodes) if (n.type === "SpotSeparation" || n.type === "InkLayer") m.set(n.id, paletteInkCount(doc, n.id));
    return m;
  }, [doc]);
  const errorCount = diagnostics.filter((d) => d.severity === "error").length;
  const warnCount = diagnostics.length - errorCount;

  // Drop a selection whose node was removed (or undone away).
  useEffect(() => {
    if (selected !== null && !doc.nodes.some((n) => n.id === selected)) setSelected(null);
  }, [doc, selected]);

  // --- Measurement -----------------------------------------------------------

  const measure = useCallback(() => {
    const anchors: Record<string, Point> = {};
    const heights: Record<string, number> = {};
    for (const [id, card] of cardEls.current) {
      if (card.offsetWidth === 0) continue; // hidden
      heights[id] = card.offsetHeight;
      for (const jack of card.querySelectorAll<HTMLElement>("[data-endpoint]")) {
        const ep = jack.dataset["endpoint"];
        const dir = jack.dataset["dir"];
        const c = localCenter(jack, card);
        if (ep !== undefined && dir !== undefined && c !== null) anchors[`${dir}:${ep}`] = { x: Math.round(c.x * 2) / 2, y: Math.round(c.y * 2) / 2 };
      }
    }
    const next: Geometry = { anchors, heights };
    if (!sameGeometry(geoRef.current, next)) {
      geoRef.current = next;
      setGeo(next);
    }
  }, []);

  const resizeObserver = useMemo(() => (typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => measure())), [measure]);
  useEffect(() => () => resizeObserver?.disconnect(), [resizeObserver]);

  const cardRef = useCallback(
    (nodeId: string, el: HTMLElement | null) => {
      const prev = cardEls.current.get(nodeId);
      if (prev !== undefined && prev !== el) resizeObserver?.unobserve(prev);
      if (el === null) cardEls.current.delete(nodeId);
      else {
        cardEls.current.set(nodeId, el);
        resizeObserver?.observe(el);
      }
    },
    [resizeObserver],
  );

  useLayoutEffect(() => {
    measure();
  }, [doc, bypassed, diagnostics, measure]);

  useEffect(() => {
    latest.current.onMeasured(geo.heights);
  }, [geo.heights]);

  // Viewport size.
  useLayoutEffect(() => {
    const el = viewportRef.current;
    if (el === null) return;
    const update = (): void => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      setSize((s) => (s.w === w && s.h === h ? s : { w, h }));
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // --- Fit -------------------------------------------------------------------

  const fitNow = useCallback(() => {
    const { w, h } = { w: viewportRef.current?.clientWidth ?? 0, h: viewportRef.current?.clientHeight ?? 0 };
    if (w === 0 || h === 0) return false;
    setView(fitViewToBoxes(nodeBoxes(resolved, geoRef.current.heights), w, h, FIT_PADDING));
    return true;
  }, [resolved]);

  useEffect(() => {
    pendingFit.current = true;
  }, [fitToken]);

  useEffect(() => {
    if (!pendingFit.current || size.w === 0 || size.h === 0) return;
    if (!doc.nodes.every((n) => geo.heights[n.id] !== undefined)) return;
    if (fitNow()) pendingFit.current = false;
  }, [size, geo.heights, resolved, doc, fitNow, fitToken]);

  // --- Zoom ------------------------------------------------------------------

  const zoomBy = useCallback((factor: number, sx?: number, sy?: number) => {
    const el = viewportRef.current;
    const cx = sx ?? (el?.clientWidth ?? 0) / 2;
    const cy = sy ?? (el?.clientHeight ?? 0) / 2;
    setView((v) => zoomAround(v, v.zoom * factor, cx, cy));
  }, []);

  useEffect(() => {
    const el = viewportRef.current;
    if (el === null) return;
    const onWheel = (e: WheelEvent): void => {
      if (e.defaultPrevented) return; // a knob took it
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const factor = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
      zoomBy(factor, e.clientX - rect.left, e.clientY - rect.top);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomBy]);

  // --- Wiring ----------------------------------------------------------------

  const clientToWorld = useCallback((clientX: number, clientY: number): Point => {
    const rect = viewportRef.current?.getBoundingClientRect();
    return screenToWorld(viewRef.current, clientX - (rect?.left ?? 0), clientY - (rect?.top ?? 0));
  }, []);

  const flashRejected = useCallback((endpoint: string) => {
    setRejected(endpoint);
    window.setTimeout(() => setRejected((r) => (r === endpoint ? null : r)), 420);
  }, []);

  const endWire = useCallback(() => {
    wireRef.current = null;
    setWire(null);
    setCursor(null);
  }, []);

  const finishDrop = useCallback(
    (g: WireGesture, target: string | null) => {
      const p = latest.current;
      endWire();
      if (target === null) {
        if (g.lifted !== null) {
          p.onDisconnect(g.lifted);
          p.playFoley("jackPull");
        }
        return;
      }
      if (target === g.lifted) return; // put back where it was
      if (g.compatible.has(target)) {
        const ok = g.lifted !== null ? p.onRepatch(g.lifted, g.from, target) : p.onConnect(g.from, target);
        p.playFoley(ok ? "jackSnap" : "errorBuzz");
        if (!ok) flashRejected(target);
        return;
      }
      p.playFoley("errorBuzz");
      flashRejected(target);
    },
    [endWire, flashRejected],
  );

  const jackUnder = (clientX: number, clientY: number): string | null => {
    const el = document.elementFromPoint(clientX, clientY);
    const jack = el?.closest<HTMLElement>('[data-endpoint][data-dir="in"]');
    return jack?.dataset["endpoint"] ?? null;
  };

  // Window listeners while a wire is live.
  useEffect(() => {
    if (wire === null) return;
    const onMove = (e: PointerEvent): void => {
      const g = wireRef.current;
      if (g === null) return;
      if (!g.moved && Math.hypot(e.clientX - g.startX, e.clientY - g.startY) > DRAG_SLOP_PX) g.moved = true;
      const hover = jackUnder(e.clientX, e.clientY);
      if (hover !== g.hover) {
        g.hover = hover;
        setWire({ ...g });
      }
      setCursor(clientToWorld(e.clientX, e.clientY));
    };
    const onUp = (e: PointerEvent): void => {
      const g = wireRef.current;
      if (g === null || g.sticky || e.pointerId !== g.pointerId) return;
      if (!g.moved) {
        if (g.lifted !== null) {
          // A click on a patched input: pull its cable.
          endWire();
          latest.current.onDisconnect(g.lifted);
          latest.current.playFoley("jackPull");
        } else {
          // A click on an output: keep the cable in hand until the next click.
          g.sticky = true;
          setWire({ ...g });
        }
        return;
      }
      finishDrop(g, jackUnder(e.clientX, e.clientY));
    };
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape") endWire();
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", endWire);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", endWire);
      window.removeEventListener("keydown", onKey);
    };
    // Re-bind only when a wire starts or ends; the gesture itself lives in wireRef.
  }, [wire === null, clientToWorld, endWire, finishDrop]);

  const startWire = useCallback(
    (from: string, lifted: string | null, pointerId: number, clientX: number, clientY: number, sticky: boolean) => {
      const { doc: d } = latest.current;
      const type = portTypeOf(d, from, "out");
      if (type === null) return;
      const base = lifted === null ? d : { ...d, edges: d.edges.filter((e) => e.to !== lifted) };
      const g: WireGesture = {
        from,
        type,
        compatible: compatibleInputs(base, from),
        lifted,
        pointerId,
        startX: clientX,
        startY: clientY,
        moved: false,
        sticky,
        hover: null,
      };
      wireRef.current = g;
      setWire(g);
      setCursor(clientToWorld(clientX, clientY));
    },
    [clientToWorld],
  );

  const onJackPointerDown = useCallback(
    (e: ReactPointerEvent<HTMLButtonElement>, endpoint: string, dir: JackDirection) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.preventDefault();
      setMenuOpen(false);
      const g = wireRef.current;
      if (dir === "out") {
        startWire(endpoint, null, e.pointerId, e.clientX, e.clientY, false);
        return;
      }
      if (g !== null && g.sticky) {
        finishDrop(g, endpoint);
        return;
      }
      const edge = latest.current.doc.edges.find((x) => x.to === endpoint);
      if (edge !== undefined) startWire(edge.from, endpoint, e.pointerId, e.clientX, e.clientY, false);
    },
    [startWire, finishDrop],
  );

  const onJackActivate = useCallback(
    (endpoint: string, dir: JackDirection) => {
      const g = wireRef.current;
      if (dir === "out") {
        if (g !== null && g.from === endpoint) endWire();
        else startWire(endpoint, null, -1, 0, 0, true);
        return;
      }
      if (g !== null) {
        finishDrop(g, endpoint);
        return;
      }
      if (latest.current.doc.edges.some((x) => x.to === endpoint)) {
        latest.current.onDisconnect(endpoint);
        latest.current.playFoley("jackPull");
      }
    },
    [startWire, finishDrop, endWire],
  );

  const onCableClick = useCallback((edge: GraphEdge) => {
    latest.current.onDisconnect(edge.to);
    latest.current.playFoley("jackPull");
  }, []);

  // --- Node drag & pan -------------------------------------------------------

  const onHeaderPointerDown = useCallback((e: ReactPointerEvent<HTMLElement>, nodeId: string) => {
    if (e.button !== 0 || spaceHeld.current) return;
    if ((e.target as Element).closest("button") !== null) return;
    e.preventDefault();
    e.stopPropagation();
    setSelected(nodeId);
    setMenuOpen(false);
    const start = latest.current.positions[nodeId] ?? resolvedRef.current[nodeId];
    if (start === undefined) return;
    const pointerId = e.pointerId;
    const sx = e.clientX;
    const sy = e.clientY;
    let moved = false;
    let last = start;
    const onMove = (ev: PointerEvent): void => {
      if (ev.pointerId !== pointerId) return;
      const z = viewRef.current.zoom;
      const dx = (ev.clientX - sx) / z;
      const dy = (ev.clientY - sy) / z;
      if (!moved && Math.hypot(ev.clientX - sx, ev.clientY - sy) < DRAG_SLOP_PX) return;
      moved = true;
      const next = { x: snapToGrid(start.x + dx, NODE_SNAP), y: snapToGrid(start.y + dy, NODE_SNAP) };
      if (next.x !== last.x || next.y !== last.y) {
        last = next;
        latest.current.onMoveNode(nodeId, next);
      }
    };
    const onUp = (ev: PointerEvent): void => {
      if (ev.pointerId !== pointerId) return;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      if (moved) latest.current.onGestureEnd();
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }, []);

  const onBoardPointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const target = e.target as Element;
    const g = wireRef.current;
    if (g !== null && g.sticky && target.closest("[data-endpoint]") === null) {
      endWire();
      return;
    }
    const onBackground = target.closest(".nc, .pb-cable__hit, .pb-toolbar, .pb-menu") === null;
    const pan = e.button === 1 || (e.button === 0 && (spaceHeld.current || onBackground));
    if (!pan) return;
    if (e.button === 0 && onBackground && !spaceHeld.current) setSelected(null);
    e.preventDefault();
    setMenuOpen(false);
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    setPanning(true);
    const start = viewRef.current;
    const sx = e.clientX;
    const sy = e.clientY;
    const pointerId = e.pointerId;
    const onMove = (ev: PointerEvent): void => {
      if (ev.pointerId !== pointerId) return;
      setView({ ...start, panX: start.panX + ev.clientX - sx, panY: start.panY + ev.clientY - sy });
    };
    const onUp = (ev: PointerEvent): void => {
      if (ev.pointerId !== pointerId) return;
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("pointerup", onUp);
      el.removeEventListener("pointercancel", onUp);
      setPanning(false);
    };
    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointercancel", onUp);
  };

  // Space (pan), Delete (remove selected), Escape (deselect).
  useEffect(() => {
    const onDown = (e: KeyboardEvent): void => {
      if (isTypingTarget(e.target)) return;
      if (e.code === "Space") {
        const t = e.target as Element | null;
        const onBoard = t === document.body || (t !== null && viewportRef.current?.contains(t) === true && t.closest("button, [role=slider]") === null);
        if (onBoard) {
          e.preventDefault();
          spaceHeld.current = true;
        }
        return;
      }
      if ((e.key === "Delete" || e.key === "Backspace") && selected !== null) {
        const t = e.target as Element | null;
        if (t !== document.body && !(t !== null && viewportRef.current?.contains(t) === true)) return;
        const node = latest.current.doc.nodes.find((n) => n.id === selected);
        if (node !== undefined && node.type !== OUTPUT_NODE_TYPE) {
          e.preventDefault();
          latest.current.onRemoveNode(selected);
          latest.current.playFoley("jackPull");
          setSelected(null);
        }
      }
    };
    const onUp = (e: KeyboardEvent): void => {
      if (e.code === "Space") spaceHeld.current = false;
    };
    const onBlur = (): void => {
      spaceHeld.current = false;
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [selected]);

  // --- Card callbacks --------------------------------------------------------

  const onParamChange = useCallback((nodeId: string, key: string, value: unknown) => {
    latest.current.onParamChange(nodeId, key, value);
    latest.current.playFoley("knobTick");
  }, []);
  const onParamCommit = useCallback(() => latest.current.onGestureEnd(), []);
  const onToggleBypass = useCallback((nodeId: string) => {
    latest.current.onToggleBypass(nodeId);
    latest.current.playFoley("switchClick");
  }, []);
  const onRemove = useCallback((nodeId: string) => {
    latest.current.onRemoveNode(nodeId);
    latest.current.playFoley("jackPull");
  }, []);

  // --- Toolbar ---------------------------------------------------------------

  const onPick = useCallback(
    (type: string) => {
      const el = viewportRef.current;
      const pos = placementAtViewportCenter(viewRef.current, el?.clientWidth ?? 0, el?.clientHeight ?? 0, resolvedRef.current);
      const id = latest.current.onAddNode(type, pos);
      setMenuOpen(false);
      if (id !== null) {
        setSelected(id);
        latest.current.playFoley("switchClick");
      } else latest.current.playFoley("errorBuzz");
    },
    [],
  );
  const closeMenu = useCallback(() => setMenuOpen(false), []);

  const onAutoLayout = (): void => {
    latest.current.onAutoLayout(geoRef.current.heights);
    latest.current.playFoley("switchClick");
    pendingFit.current = true;
  };

  // --- Render ----------------------------------------------------------------

  const wireHint: WireHint | null = useMemo(
    () => (wire === null ? null : { from: wire.from, type: wire.type, compatible: wire.compatible, hover: wire.hover, lifted: wire.lifted }),
    [wire],
  );

  const anchorOf = (dir: JackDirection, endpoint: string): Point | null => {
    const ep = parseEndpoint(endpoint);
    if (ep === null) return null;
    const pos = resolved[ep.node];
    const a = geo.anchors[`${dir}:${endpoint}`];
    return pos === undefined || a === undefined ? null : { x: pos.x + a.x, y: pos.y + a.y };
  };

  const cables = doc.edges.flatMap((edge) => {
    if (wire !== null && wire.lifted === edge.to) return [];
    const a = anchorOf("out", edge.from);
    const b = anchorOf("in", edge.to);
    if (a === null || b === null) return [];
    const type = portTypeOf(doc, edge.from, "out") ?? "rgba";
    const key = edgeKey(edge);
    return [{ edge, key, type, path: computeCablePath(a.x, a.y, b.x, b.y), cycle: cycleKeys.has(key), dirty: dirtyKeys.has(key) }];
  });

  let preview: { d: string; color: string; ok: boolean } | null = null;
  if (wire !== null && cursor !== null) {
    const a = anchorOf("out", wire.from);
    const snap = wire.hover !== null && wire.compatible.has(wire.hover) ? anchorOf("in", wire.hover) : null;
    const b = snap ?? cursor;
    if (a !== null) preview = { d: computeCablePath(a.x, a.y, b.x, b.y).d, color: PORT_COLORS[wire.type], ok: snap !== null };
  }

  const pitch = PATCHBAY_GRID * view.zoom;
  const boardStyle = {
    "--pb-pitch": `${pitch}px`,
    "--pb-mark": `${Math.max(3, 7 * view.zoom)}px`,
    "--pb-x": `${view.panX}px`,
    "--pb-y": `${view.panY}px`,
  } as CSSProperties;

  return (
    <section className="patchbay" aria-label="Patchbay node board">
      <div className="pb-toolbar" role="toolbar" aria-label="Patchbay tools">
        <div className="pb-toolbar__group">
          <span className="pb-toolbar__title hw-label">PATCHBAY</span>
          <div className="pb-add">
            <button
              type="button"
              className="hw-btn hw-btn--sm hw-btn--blue"
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              data-addnode-toggle
              onClick={() => setMenuOpen((o) => !o)}
            >
              + ADD NODE
            </button>
            {menuOpen ? <AddNodeMenu onPick={onPick} onClose={closeMenu} /> : null}
          </div>
          <button type="button" className="hw-btn hw-btn--sm" onClick={onAutoLayout}>
            AUTO LAYOUT
          </button>
          <button
            type="button"
            className="hw-btn hw-btn--sm"
            onClick={() => {
              fitNow();
            }}
          >
            FIT
          </button>
        </div>
        <div className="pb-toolbar__group">
          <div className="pb-zoom" role="group" aria-label="Zoom">
            <button type="button" className="pb-zoom__btn" aria-label="Zoom out" onClick={() => zoomBy(1 / ZOOM_STEP)}>
              −
            </button>
            <output className="pb-zoom__readout hw-mono" aria-live="polite">
              {Math.round(view.zoom * 100)}%
            </output>
            <button type="button" className="pb-zoom__btn" aria-label="Zoom in" onClick={() => zoomBy(ZOOM_STEP)}>
              +
            </button>
          </div>
          <span className="pb-badge hw-mono" data-errors={errorCount > 0} data-warnings={errorCount === 0 && warnCount > 0} role="status">
            <span>{String(doc.nodes.length).padStart(2, "0")} NODES</span>
            <span>{String(doc.edges.length).padStart(2, "0")} CABLES</span>
            <span className="pb-badge__diag">
              {errorCount > 0 ? `${errorCount} ERR` : warnCount > 0 ? `${warnCount} WARN` : "OK"}
            </span>
          </span>
        </div>
      </div>

      <div
        ref={viewportRef}
        className="pb-viewport"
        style={boardStyle}
        data-panning={panning}
        data-wiring={wire !== null}
        onPointerDown={onBoardPointerDown}
        onAuxClick={(e) => e.preventDefault()}
      >
        <div className="pb-world" style={{ transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.zoom})` }}>
          <svg className="pb-cables" width="1" height="1" aria-hidden="true">
            {cables.map(({ edge, key, type, path, cycle, dirty }) => (
              <g key={key} className="pb-cable" data-edge={key} data-type={type} data-cycle={cycle} data-dirty={dirty} style={{ "--cable": cycle ? "#FF3B1D" : PORT_COLORS[type] } as CSSProperties}>
                <path d={path.d} className="pb-cable__casing" />
                <path d={path.d} className="pb-cable__core" />
                {type === "palette" && !cycle ? <path d={path.d} className="pb-cable__thread" /> : null}
                {dirty ? <path key={`pulse-${generation}`} d={path.d} className="pb-cable__pulse" /> : null}
                <rect x={path.midX - 5} y={path.midY - 5} width={10} height={10} className="pb-cable__tab" />
                <path
                  d={path.d}
                  className="pb-cable__hit"
                  onPointerDown={(e) => e.stopPropagation()}
                  onClick={() => onCableClick(edge)}
                >
                  <title>{`${edge.from} → ${edge.to} (${PORT_LABELS[type]}). Click to pull.`}</title>
                </path>
              </g>
            ))}
          </svg>

          {doc.nodes.map((node, i) => {
            const pos = resolved[node.id];
            if (pos === undefined) return null;
            return (
              <NodeCard
                key={node.id}
                node={node}
                def={NODE_REGISTRY.get(node.type)}
                index={i}
                position={pos}
                selected={selected === node.id}
                dirty={dirtyNodes.has(node.id)}
                bypassed={bypassed.has(node.id)}
                canBypass={bypassable.has(node.id)}
                diagnostics={diagByNode.get(node.id) ?? EMPTY_DIAGS}
                driven={driven}
                wire={wireHint}
                inkCount={inkCounts.get(node.id) ?? null}
                rejected={rejected}
                onHeaderPointerDown={onHeaderPointerDown}
                onJackPointerDown={onJackPointerDown}
                onJackActivate={onJackActivate}
                onParamChange={onParamChange}
                onParamCommit={onParamCommit}
                onToggleBypass={onToggleBypass}
                onRemove={onRemove}
                cardRef={cardRef}
              />
            );
          })}

          {preview !== null ? (
            <svg className="pb-cables pb-cables--live" width="1" height="1" aria-hidden="true">
              <path d={preview.d} className="pb-live__casing" />
              <path d={preview.d} className="pb-live__core" data-ok={preview.ok} style={{ stroke: preview.color }} />
            </svg>
          ) : null}
        </div>

        {doc.nodes.length === 0 ? <p className="pb-empty hw-label">EMPTY BED // + ADD NODE TO START PATCHING</p> : null}
        {wire !== null && wire.sticky ? <p className="pb-hint hw-label">CABLE IN HAND // CLICK AN INPUT JACK · ESC TO DROP</p> : null}
      </div>
    </section>
  );
}

export const PatchbayCanvas = memo(PatchbayCanvasImpl);
