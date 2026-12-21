import { describe, expect, it, vi } from "vitest";

import {
  FOLEY_SOUNDS,
  FoleyEngine,
  KNOB_TICK_COOLDOWN_MS,
  defaultAudioContextFactory,
  type AudioContextLike,
  type AudioNodeLike,
  type AudioParamLike,
} from "../src/lib/foley";

interface Recorder {
  readonly ctx: AudioContextLike & { state: string };
  readonly created: string[];
  readonly started: number[];
  readonly connections: Array<[string, string]>;
  readonly resume: ReturnType<typeof vi.fn>;
}

function param(): AudioParamLike {
  return { value: 0, setValueAtTime: vi.fn(), exponentialRampToValueAtTime: vi.fn() };
}

function mockContext(state = "running"): Recorder {
  const created: string[] = [];
  const started: number[] = [];
  const connections: Array<[string, string]> = [];
  const node = (kind: string): AudioNodeLike & { kind: string } => {
    created.push(kind);
    const self = {
      kind,
      connect: (dest: AudioNodeLike) => {
        connections.push([kind, (dest as { kind?: string }).kind ?? "?"]);
        return dest;
      },
    };
    return self;
  };
  const resume = vi.fn(async () => {
    ctx.state = "running";
  });
  const ctx = {
    currentTime: 1.5,
    sampleRate: 48_000,
    state,
    destination: { kind: "destination", connect: () => undefined } as AudioNodeLike,
    resume,
    close: vi.fn(async () => undefined),
    createBuffer: (_channels: number, length: number) => {
      created.push("buffer");
      const data = new Float32Array(length);
      return { getChannelData: () => data };
    },
    createBufferSource: () => ({
      ...node("source"),
      buffer: null,
      start: (when?: number) => started.push(when ?? 0),
      stop: () => undefined,
    }),
    createOscillator: () => ({
      ...node("osc"),
      type: "sine",
      frequency: param(),
      start: (when?: number) => started.push(when ?? 0),
      stop: () => undefined,
    }),
    createGain: () => ({ ...node("gain"), gain: param() }),
    createBiquadFilter: () => ({ ...node("filter"), type: "lowpass", frequency: param(), Q: param() }),
  };
  return { ctx, created, started, connections, resume };
}

function engineWith(rec: Recorder | null, clock = { t: 0 }) {
  const factory = vi.fn(() => rec?.ctx ?? null);
  const engine = new FoleyEngine({ createContext: factory, now: () => clock.t });
  return { engine, factory, clock };
}

describe("FoleyEngine", () => {
  it("is disabled by default and never creates a context while off", () => {
    const rec = mockContext();
    const { engine, factory } = engineWith(rec);
    expect(engine.isEnabled()).toBe(false);
    for (const s of FOLEY_SOUNDS) expect(engine.play(s)).toBe(false);
    expect(factory).not.toHaveBeenCalled();
    expect(engine.hasContext()).toBe(false);
  });

  it("enabling alone does not create a context; the first play does", () => {
    const rec = mockContext();
    const { engine, factory } = engineWith(rec);
    engine.setEnabled(true);
    expect(engine.isEnabled()).toBe(true);
    expect(factory).not.toHaveBeenCalled();
    expect(engine.play("jackSnap")).toBe(true);
    expect(factory).toHaveBeenCalledTimes(1);
    engine.play("jackPull");
    expect(factory).toHaveBeenCalledTimes(1);
  });

  it("plays every sound through filtered noise and/or an oscillator into the destination", () => {
    for (const sound of FOLEY_SOUNDS) {
      const rec = mockContext();
      const { engine } = engineWith(rec);
      engine.setEnabled(true);
      expect(engine.play(sound), sound).toBe(true);
      expect(rec.started.length, sound).toBeGreaterThan(0);
      expect(rec.started.every((t) => t === 1.5)).toBe(true);
      expect(rec.connections).toContainEqual(["gain", "destination"]);
      if (rec.created.includes("source")) {
        expect(rec.connections).toContainEqual(["source", "filter"]);
        expect(rec.connections).toContainEqual(["filter", "gain"]);
      }
    }
  });

  it("fills noise buffers that last 10-35 ms with bounded samples", () => {
    const rec = mockContext();
    const lengths: number[] = [];
    let lastData: Float32Array | null = null;
    const original = rec.ctx.createBuffer.bind(rec.ctx);
    rec.ctx.createBuffer = (channels, length, rate) => {
      lengths.push(length);
      const buf = original(channels, length, rate);
      lastData = buf.getChannelData(0);
      return buf;
    };
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    for (const s of FOLEY_SOUNDS) engine.play(s);
    for (const len of lengths) {
      const ms = (len / 48_000) * 1000;
      expect(ms).toBeGreaterThanOrEqual(10);
      expect(ms).toBeLessThanOrEqual(35);
    }
    const data = lastData as Float32Array | null;
    expect(data).not.toBeNull();
    expect(Array.from(data ?? []).every((v) => Math.abs(v) <= 1)).toBe(true);
    expect(Array.from(data ?? []).some((v) => v !== 0)).toBe(true);
  });

  it("throttles knobTick to the cooldown", () => {
    const rec = mockContext();
    const clock = { t: 1000 };
    const { engine } = engineWith(rec, clock);
    engine.setEnabled(true);
    expect(KNOB_TICK_COOLDOWN_MS).toBeGreaterThanOrEqual(40);
    expect(engine.play("knobTick")).toBe(true);
    clock.t += 10;
    expect(engine.play("knobTick")).toBe(false);
    clock.t += KNOB_TICK_COOLDOWN_MS - 11;
    expect(engine.play("knobTick")).toBe(false);
    // Other sounds are never throttled.
    expect(engine.play("switchClick")).toBe(true);
    clock.t = 1000 + KNOB_TICK_COOLDOWN_MS;
    expect(engine.play("knobTick")).toBe(true);
  });

  it("no-ops safely when Web Audio is missing", () => {
    const { engine, factory } = engineWith(null);
    engine.setEnabled(true);
    expect(engine.play("jackSnap")).toBe(false);
    expect(engine.play("jackSnap")).toBe(false);
    // Absence is remembered: no repeated construction attempts.
    expect(factory).toHaveBeenCalledTimes(1);
    expect(engine.hasContext()).toBe(false);
  });

  it("no-ops safely when constructing the context throws", () => {
    const engine = new FoleyEngine({
      createContext: () => {
        throw new Error("NotAllowedError");
      },
    });
    engine.setEnabled(true);
    expect(() => engine.play("switchClick")).not.toThrow();
    expect(engine.play("switchClick")).toBe(false);
  });

  it("no-ops safely when node creation throws", () => {
    const rec = mockContext();
    rec.ctx.createGain = () => {
      throw new Error("boom");
    };
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    expect(engine.play("jackSnap")).toBe(false);
  });

  it("asks a suspended context to resume instead of playing", async () => {
    const rec = mockContext("suspended");
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    expect(engine.play("jackSnap")).toBe(false);
    expect(rec.resume).toHaveBeenCalled();
    await Promise.resolve();
    expect(engine.play("jackSnap")).toBe(true);
  });

  it("swallows a rejected resume", async () => {
    const rec = mockContext("suspended");
    rec.resume.mockImplementation(async () => {
      throw new Error("denied");
    });
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    expect(engine.play("jackPull")).toBe(false);
    await Promise.resolve();
    expect(engine.play("jackPull")).toBe(false);
  });

  it("does nothing on a closed context, and dispose closes it", () => {
    const rec = mockContext();
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    engine.play("jackSnap");
    engine.dispose();
    expect(rec.ctx.close).toHaveBeenCalled();
    expect(engine.hasContext()).toBe(false);

    const closed = mockContext("closed");
    const e2 = engineWith(closed).engine;
    e2.setEnabled(true);
    expect(e2.play("jackSnap")).toBe(false);
  });

  it("can be turned back off", () => {
    const rec = mockContext();
    const { engine } = engineWith(rec);
    engine.setEnabled(true);
    engine.setEnabled(false);
    expect(engine.play("jackSnap")).toBe(false);
  });

  it("default factory returns null where AudioContext is absent (Node)", () => {
    expect("AudioContext" in globalThis).toBe(false);
    expect(defaultAudioContextFactory()).toBeNull();
  });
});
