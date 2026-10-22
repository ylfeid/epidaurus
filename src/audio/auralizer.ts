// Web Audio side: the dry voice and the background noise, each convolved with
// the listening response of every computed variant at once, so switching
// variants mid-phrase is a 60 ms crossfade rather than a restart.
import { background, speech } from './voice.ts';

export interface Responses {
  speech: Float32Array; // listening IR from the stage, at the context rate
  noise: Float32Array | null; // from the noise source, or null if not computed
}

interface Chain {
  speech: ConvolverNode;
  noise: ConvolverNode | null;
  gain: GainNode;
}

const FADE = 0.06;

export class Auralizer {
  readonly context: AudioContext;
  readonly analyser: AnalyserNode;
  private readonly master: GainNode;
  private readonly speechBus: GainNode;
  private readonly noiseBus: GainNode;
  private readonly dryGain: GainNode;
  private readonly dry: { speech: AudioBuffer; noise: AudioBuffer };
  private chains = new Map<string, Chain>();
  private sources: AudioBufferSourceNode[] = [];
  private active: string | null = null;
  playing = false;

  constructor() {
    this.context = new AudioContext();
    const ctx = this.context;
    const sr = ctx.sampleRate;
    const buffer = (data: Float32Array) => {
      const b = ctx.createBuffer(1, data.length, sr);
      b.copyToChannel(data as Float32Array<ArrayBuffer>, 0);
      return b;
    };
    this.dry = { speech: buffer(speech(sr)), noise: buffer(background(sr)) };
    this.master = ctx.createGain();
    this.analyser = ctx.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyser.smoothingTimeConstant = 0;
    this.master.connect(this.analyser).connect(ctx.destination);
    this.speechBus = ctx.createGain();
    this.noiseBus = ctx.createGain();
    this.dryGain = ctx.createGain();
    this.dryGain.gain.value = 0;
    this.dryGain.connect(this.master);
    // The dry path carries the same voice and noise mix, as if heard at 10 m in free field.
    this.speechBus.connect(this.dryGain);
    this.noiseBus.connect(this.dryGain);
  }

  get sampleRate() {
    return this.context.sampleRate;
  }

  // Install (or replace) the responses for one variant.
  setResponses(key: string, r: Responses) {
    this.chains.get(key)?.gain.disconnect();
    const ctx = this.context;
    const conv = (ir: Float32Array) => {
      const c = ctx.createConvolver();
      c.normalize = false;
      const b = ctx.createBuffer(1, ir.length, ctx.sampleRate);
      b.copyToChannel(ir as Float32Array<ArrayBuffer>, 0);
      c.buffer = b;
      return c;
    };
    const gain = ctx.createGain();
    gain.gain.value = key === this.active ? 1 : 0;
    const chain: Chain = { speech: conv(r.speech), noise: r.noise ? conv(r.noise) : null, gain };
    this.speechBus.connect(chain.speech).connect(gain);
    if (chain.noise) this.noiseBus.connect(chain.noise).connect(gain);
    gain.connect(this.master);
    this.chains.set(key, chain);
  }

  has(key: string) {
    return this.chains.has(key);
  }

  clear() {
    for (const c of this.chains.values()) c.gain.disconnect();
    this.chains.clear();
  }

  // Which variant is heard ('dry' bypasses the theatre).
  select(key: string) {
    const t = this.context.currentTime;
    this.active = key;
    for (const [k, c] of this.chains) c.gain.gain.setTargetAtTime(k === key ? 1 : 0, t, FADE / 3);
    this.dryGain.gain.setTargetAtTime(key === 'dry' ? 1 : 0, t, FADE / 3);
  }

  // Voice and noise levels in dB.
  setLevels(speechDb: number, noiseDb: number) {
    const t = this.context.currentTime;
    this.speechBus.gain.setTargetAtTime(10 ** (speechDb / 20), t, 0.02);
    this.noiseBus.gain.setTargetAtTime(10 ** (noiseDb / 20), t, 0.02);
  }

  async play() {
    await this.context.resume();
    this.stop();
    const ctx = this.context;
    const start = ctx.currentTime + 0.05;
    for (const [buf, bus] of [
      [this.dry.speech, this.speechBus],
      [this.dry.noise, this.noiseBus],
    ] as const) {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.connect(bus);
      src.start(start);
      this.sources.push(src);
    }
    this.playing = true;
  }

  stop() {
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        // already stopped
      }
      s.disconnect();
    }
    this.sources = [];
    this.playing = false;
  }
}
