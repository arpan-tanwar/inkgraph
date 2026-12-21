/**
 * Optional Web Audio micro-foley: tiny synthesized clicks for patching,
 * switching and turning knobs.
 *
 * Off by default. No `AudioContext` exists until the engine is enabled and a
 * sound is actually played (which should happen inside a user gesture, so
 * browsers start the context running). Every sound is a 10–35 ms filtered
 * noise burst and/or a short oscillator blip with a percussive envelope.
 * Missing, suspended, closed or throwing Web Audio turns `play` into a
 * silent no-op: foley must never break editing.
 */

export type FoleySound = "jackSnap" | "jackPull" | "switchClick" | "knobTick" | "errorBuzz";

export const FOLEY_SOUNDS: readonly FoleySound[] = ["jackSnap", "jackPull", "switchClick", "knobTick", "errorBuzz"];

/** Minimum spacing between knob ticks, so fast drags stay crisp instead of buzzing. */
export const KNOB_TICK_COOLDOWN_MS = 40;

// ---------------------------------------------------------------------------
// Minimal Web Audio surface (mockable in tests)
// ---------------------------------------------------------------------------

export interface AudioParamLike {
  value: number;
  setValueAtTime(value: number, time: number): unknown;
  exponentialRampToValueAtTime(value: number, time: number): unknown;
}

export interface AudioNodeLike {
  connect(destination: AudioNodeLike): unknown;
}

export interface AudioBufferLike {
  getChannelData(channel: number): Float32Array;
}

export interface AudioBufferSourceLike extends AudioNodeLike {
  buffer: AudioBufferLike | null;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface OscillatorLike extends AudioNodeLike {
  type: string;
  readonly frequency: AudioParamLike;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface GainLike extends AudioNodeLike {
  readonly gain: AudioParamLike;
}

export interface BiquadFilterLike extends AudioNodeLike {
  type: string;
  readonly frequency: AudioParamLike;
  readonly Q: AudioParamLike;
}

export interface AudioContextLike {
  readonly currentTime: number;
  readonly sampleRate: number;
  readonly state: string;
  readonly destination: AudioNodeLike;
  resume?(): Promise<void>;
  close?(): Promise<void>;
  createBuffer(channels: number, length: number, sampleRate: number): AudioBufferLike;
  createBufferSource(): AudioBufferSourceLike;
  createOscillator(): OscillatorLike;
  createGain(): GainLike;
  createBiquadFilter(): BiquadFilterLike;
}

export type AudioContextFactory = () => AudioContextLike | null;

/** Builds a real `AudioContext` (or `webkitAudioContext`), or `null` where Web Audio is absent. */
export const defaultAudioContextFactory: AudioContextFactory = () => {
  const g = globalThis as unknown as {
    AudioContext?: new () => unknown;
    webkitAudioContext?: new () => unknown;
  };
  const Ctor = g.AudioContext ?? g.webkitAudioContext;
  return Ctor === undefined ? null : (new Ctor() as AudioContextLike);
};

// ---------------------------------------------------------------------------
// Voices
// ---------------------------------------------------------------------------

interface NoiseLayer {
  readonly ms: number;
  readonly filter: "highpass" | "bandpass" | "lowpass";
  readonly freq: number;
  readonly q: number;
  readonly gain: number;
}

interface ToneLayer {
  readonly ms: number;
  readonly wave: "sine" | "square" | "triangle" | "sawtooth";
  readonly from: number;
  readonly to: number;
  readonly gain: number;
}

interface Voice {
  readonly noise?: NoiseLayer;
  readonly tone?: ToneLayer;
}

const VOICES: Readonly<Record<FoleySound, Voice>> = {
  // Jack seated: bright transient + a fast downward ping.
  jackSnap: {
    noise: { ms: 16, filter: "highpass", freq: 2600, q: 0.8, gain: 0.55 },
    tone: { ms: 12, wave: "triangle", from: 1900, to: 620, gain: 0.35 },
  },
  // Jack withdrawn: duller scrape with a falling pitch.
  jackPull: {
    noise: { ms: 30, filter: "bandpass", freq: 950, q: 1.2, gain: 0.45 },
    tone: { ms: 24, wave: "sine", from: 520, to: 190, gain: 0.25 },
  },
  // Toggle detent: very short, very bright.
  switchClick: {
    noise: { ms: 10, filter: "highpass", freq: 4200, q: 0.7, gain: 0.5 },
    tone: { ms: 8, wave: "square", from: 3200, to: 2400, gain: 0.12 },
  },
  // Knob detent: a quiet tick.
  knobTick: {
    noise: { ms: 10, filter: "highpass", freq: 5600, q: 0.9, gain: 0.22 },
  },
  // Rejected patch: low filtered buzz.
  errorBuzz: {
    noise: { ms: 20, filter: "lowpass", freq: 700, q: 0.7, gain: 0.18 },
    tone: { ms: 35, wave: "square", from: 118, to: 96, gain: 0.22 },
  },
};

const MIN_GAIN = 0.0001;

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

export interface FoleyEngineOptions {
  readonly createContext?: AudioContextFactory;
  /** Clock in ms (defaults to `performance.now()` / `Date.now()`). */
  readonly now?: () => number;
  readonly knobTickCooldownMs?: number;
  /** Master volume, 0..1 (default 0.6). */
  readonly volume?: number;
}

const defaultNow = (): number =>
  typeof globalThis.performance?.now === "function" ? globalThis.performance.now() : Date.now();

export class FoleyEngine {
  #enabled = false;
  #ctx: AudioContextLike | null = null;
  #master: GainLike | null = null;
  #unavailable = false;
  #lastKnobTick = Number.NEGATIVE_INFINITY;
  #seed = 0x2545f491;
  readonly #createContext: AudioContextFactory;
  readonly #now: () => number;
  readonly #cooldown: number;
  readonly #volume: number;

  constructor(options: FoleyEngineOptions = {}) {
    this.#createContext = options.createContext ?? defaultAudioContextFactory;
    this.#now = options.now ?? defaultNow;
    this.#cooldown = options.knobTickCooldownMs ?? KNOB_TICK_COOLDOWN_MS;
    this.#volume = Math.min(1, Math.max(0, options.volume ?? 0.6));
  }

  isEnabled(): boolean {
    return this.#enabled;
  }

  setEnabled(enabled: boolean): void {
    this.#enabled = enabled;
    if (enabled) this.#tryResume();
  }

  /** True once a context has been created. */
  hasContext(): boolean {
    return this.#ctx !== null;
  }

  /**
   * Play `sound`. Returns `true` if it was scheduled, `false` if foley is
   * off, throttled, or Web Audio is unavailable right now.
   */
  play(sound: FoleySound): boolean {
    if (!this.#enabled) return false;
    const voice = VOICES[sound];
    if (voice === undefined) return false;

    const now = this.#now();
    if (sound === "knobTick") {
      if (now - this.#lastKnobTick < this.#cooldown) return false;
      this.#lastKnobTick = now;
    }

    const ctx = this.#context();
    if (ctx === null) return false;
    if (ctx.state === "closed") return false;
    if (ctx.state === "suspended") {
      this.#tryResume();
      return false;
    }

    try {
      const master = this.#masterGain(ctx);
      const t0 = ctx.currentTime;
      if (voice.noise !== undefined) this.#playNoise(ctx, master, voice.noise, t0);
      if (voice.tone !== undefined) this.#playTone(ctx, master, voice.tone, t0);
      return true;
    } catch {
      return false;
    }
  }

  /** Close the context (if any). The engine can be used again afterwards. */
  dispose(): void {
    const ctx = this.#ctx;
    this.#ctx = null;
    this.#master = null;
    if (ctx?.close !== undefined) {
      try {
        void ctx.close().catch(() => undefined);
      } catch {
        // ignore
      }
    }
  }

  #context(): AudioContextLike | null {
    if (this.#ctx !== null) return this.#ctx;
    if (this.#unavailable) return null;
    try {
      this.#ctx = this.#createContext();
    } catch {
      this.#ctx = null;
    }
    if (this.#ctx === null) this.#unavailable = true;
    return this.#ctx;
  }

  #tryResume(): void {
    const ctx = this.#ctx;
    if (ctx === null || ctx.state !== "suspended" || ctx.resume === undefined) return;
    try {
      void ctx.resume().catch(() => undefined);
    } catch {
      // ignore
    }
  }

  #masterGain(ctx: AudioContextLike): GainLike {
    if (this.#master !== null) return this.#master;
    const master = ctx.createGain();
    master.gain.value = this.#volume;
    master.connect(ctx.destination);
    this.#master = master;
    return master;
  }

  #envelope(ctx: AudioContextLike, peak: number, t0: number, ms: number): GainLike {
    const env = ctx.createGain();
    env.gain.setValueAtTime(Math.max(MIN_GAIN, peak), t0);
    env.gain.exponentialRampToValueAtTime(MIN_GAIN, t0 + ms / 1000);
    return env;
  }

  #random(): number {
    // xorshift32: deterministic, allocation-free white noise.
    let x = this.#seed;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.#seed = x >>> 0;
    return this.#seed / 4294967296;
  }

  #playNoise(ctx: AudioContextLike, master: GainLike, layer: NoiseLayer, t0: number): void {
    const length = Math.max(1, Math.round((ctx.sampleRate * layer.ms) / 1000));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      const decay = 1 - i / data.length;
      data[i] = (this.#random() * 2 - 1) * decay * decay;
    }
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const filter = ctx.createBiquadFilter();
    filter.type = layer.filter;
    filter.frequency.value = layer.freq;
    filter.Q.value = layer.q;
    const env = this.#envelope(ctx, layer.gain, t0, layer.ms);
    src.connect(filter);
    filter.connect(env);
    env.connect(master);
    src.start(t0);
    src.stop(t0 + layer.ms / 1000 + 0.005);
  }

  #playTone(ctx: AudioContextLike, master: GainLike, layer: ToneLayer, t0: number): void {
    const osc = ctx.createOscillator();
    osc.type = layer.wave;
    osc.frequency.setValueAtTime(layer.from, t0);
    osc.frequency.exponentialRampToValueAtTime(Math.max(1, layer.to), t0 + layer.ms / 1000);
    const env = this.#envelope(ctx, layer.gain, t0, layer.ms);
    osc.connect(env);
    env.connect(master);
    osc.start(t0);
    osc.stop(t0 + layer.ms / 1000 + 0.005);
  }
}
