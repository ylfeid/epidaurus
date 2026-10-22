// Dry test signals, synthesized so there is nothing to license: a formant
// speech synthesizer (Klatt-style cascade resonators on a polynomial glottal
// pulse), crowd babble from several such voices, and gusting wind.

type Formants = [number, number, number, number];

interface Phone {
  kind: 'vowel' | 'nasal' | 'fricative' | 'stop' | 'approximant' | 'pause';
  formants?: Formants;
  noise?: [number, number]; // centre, bandwidth of a fricative or burst
  ms: number;
  voiced?: boolean;
}

// Formant targets (Hz) in the style of Peterson & Barney's male averages.
const V = (f1: number, f2: number, f3: number, ms = 130): Phone => ({ kind: 'vowel', formants: [f1, f2, f3, 3500], ms, voiced: true });

const PHONES: Record<string, Phone> = {
  a: V(730, 1090, 2440),
  e: V(530, 1840, 2480),
  i: V(270, 2290, 3010),
  o: V(570, 840, 2410),
  u: V(300, 870, 2240),
  ē: V(480, 1900, 2550, 190),
  ō: V(500, 800, 2450, 200),
  m: { kind: 'nasal', formants: [250, 1100, 2300, 3500], ms: 80, voiced: true },
  n: { kind: 'nasal', formants: [250, 1600, 2600, 3500], ms: 75, voiced: true },
  l: { kind: 'approximant', formants: [360, 1300, 2700, 3500], ms: 70, voiced: true },
  r: { kind: 'approximant', formants: [420, 1300, 1600, 3500], ms: 60, voiced: true },
  s: { kind: 'fricative', noise: [6000, 2500], ms: 110 },
  h: { kind: 'fricative', noise: [1500, 3000], ms: 60 },
  th: { kind: 'fricative', noise: [4500, 4000], ms: 90 },
  p: { kind: 'stop', noise: [900, 1500], ms: 80 },
  t: { kind: 'stop', noise: [4000, 2500], ms: 80 },
  k: { kind: 'stop', noise: [2000, 1500], ms: 85 },
  d: { kind: 'stop', noise: [3500, 2500], ms: 70, voiced: true },
  _: { kind: 'pause', ms: 140 },
};

// "ō paides Hellēnōn, ite" — the opening of the Persians' battle cry in
// Aeschylus' *Persians* (472 BC), spoken twice with a pause.
export const PHRASE = 'ō p a i d e s _ h e l l ē n ō n _ _ i t e _ _ _ ō p a i d e s _ h e l l ē n ō n _ _ i t e';

const SYLLABLES = ['ka', 'te', 'lo', 'mi', 'pa', 'nē', 'so', 'thu', 'ri', 'do', 'ma', 'le', 'sō', 'ne', 'ta', 'hi'];

class Resonator {
  private y1 = 0;
  private y2 = 0;
  a = 1;
  b = 0;
  c = 0;
  set(f: number, bw: number, sr: number) {
    const r = Math.exp((-Math.PI * bw) / sr);
    this.c = -r * r;
    this.b = 2 * r * Math.cos((2 * Math.PI * f) / sr);
    this.a = 1 - this.b - this.c;
  }
  run(x: number) {
    const y = this.a * x + this.b * this.y1 + this.c * this.y2;
    this.y2 = this.y1;
    this.y1 = y;
    return y;
  }
}

// Deterministic pseudo-random numbers, so the signals are the same every load.
const rng = (seed: number) => {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
};

export interface VoiceOptions {
  sampleRate: number;
  f0: number; // Hz at the start of a phrase
  rate?: number; // speaking-rate factor
  seed?: number;
}

// Synthesize a sequence of phone symbols separated by spaces.
export const speak = (text: string, o: VoiceOptions) => {
  const sr = o.sampleRate;
  const rand = rng(o.seed ?? 7);
  const phones = text.split(/\s+/).filter(Boolean).map((p) => PHONES[p] ?? PHONES._);
  const durations = phones.map((p) => Math.round(((p.ms / 1000) * sr) / (o.rate ?? 1)));
  const total = durations.reduce((a, b) => a + b, 0) + Math.round(0.2 * sr);
  const out = new Float32Array(total);
  const bws = [70, 100, 140, 200];
  const tract = bws.map(() => new Resonator());
  const nasalPole = new Resonator();
  nasalPole.set(270, 100, sr);
  const fric = new Resonator();
  let phase = 0;
  let formants: Formants = [500, 1500, 2500, 3500];
  let pos = 0;
  phones.forEach((p, idx) => {
    const n = durations[idx];
    const target = p.formants ?? formants;
    const start: Formants = [...formants];
    if (p.noise) fric.set(p.noise[0], p.noise[1], sr);
    for (let k = 0; k < n; k++) {
      const u = k / n;
      // Formant transitions over the first 40% of each phone.
      const blend = Math.min(1, u / 0.4);
      const cur = start.map((f, m) => f + (target[m] - f) * blend) as Formants;
      if (k % 32 === 0) cur.forEach((f, m) => tract[m].set(f, bws[m], sr));
      // Declining pitch across the phrase, with a little jitter.
      const t = (pos + k) / sr;
      const f0 = o.f0 * (1 - 0.18 * ((pos + k) / total)) * (1 + 0.01 * Math.sin(2 * Math.PI * 5.3 * t)) * (1 + 0.004 * (rand() - 0.5));
      phase += f0 / sr;
      if (phase >= 1) phase -= 1;
      // KLGLOTT88 pulse: 27·t²·(1 − t)/4 over a 60% open phase, differentiated for lip radiation.
      const open = 0.6;
      const tg = phase / open;
      const glottal = phase < open ? (27 / 4) * (2 * tg - 3 * tg * tg) : 0;
      const env = Math.min(1, k / (0.012 * sr), (n - k) / (0.012 * sr));
      let x = 0;
      if (p.voiced && p.kind !== 'stop') {
        const amp = p.kind === 'vowel' ? 1 : p.kind === 'nasal' ? 0.35 : 0.6;
        x = glottal * amp * env;
      }
      let s = tract.reduce((acc, r) => r.run(acc), x);
      if (p.kind === 'nasal') s = nasalPole.run(s) * 0.8;
      if (p.kind === 'fricative' || p.kind === 'stop') {
        // Stops: closure for the first 60%, then a burst.
        const burst = p.kind === 'stop' ? (u > 0.6 ? Math.exp(-(u - 0.6) * 25) : 0) : env;
        s += fric.run((rand() * 2 - 1) * burst) * (p.kind === 'stop' ? 0.9 : 0.35);
      }
      out[pos + k] = s;
    }
    formants = target;
    pos += n;
  });
  return normalize(out, 0.5);
};

const normalize = (x: Float32Array, peak: number) => {
  let m = 0;
  for (const v of x) m = Math.max(m, Math.abs(v));
  if (m > 0) for (let k = 0; k < x.length; k++) x[k] *= peak / m;
  return x;
};

export const speech = (sampleRate: number) => speak(PHRASE, { sampleRate, f0: 128, seed: 11 });

// Crowd murmur: several voices of random syllables at different pitches and
// rates, overlapped.
export const babble = (sampleRate: number, seconds = 6, voices = 7) => {
  const out = new Float32Array(Math.round(seconds * sampleRate));
  const rand = rng(99);
  for (let v = 0; v < voices; v++) {
    const words: string[] = [];
    for (let w = 0; w < 30; w++) {
      const syl = SYLLABLES[Math.floor(rand() * SYLLABLES.length)];
      words.push(...[...syl.replace('th', 'θ')].map((ch) => (ch === 'θ' ? 'th' : ch)));
      if (rand() < 0.25) words.push('_');
    }
    const y = speak(words.join(' '), { sampleRate, f0: 95 + 130 * rand(), rate: 0.9 + 0.3 * rand(), seed: 1000 + v });
    const offset = Math.floor(rand() * sampleRate);
    for (let k = 0; k < out.length; k++) out[k] += y[(k + offset) % y.length] * (0.6 + 0.4 * rand());
  }
  return normalize(out, 0.5);
};

// Wind: brown-ish noise under a slow gust envelope, mostly below a few hundred hertz.
export const wind = (sampleRate: number, seconds = 6) => {
  const out = new Float32Array(Math.round(seconds * sampleRate));
  const rand = rng(5);
  let b = 0;
  const lp = new Resonator();
  lp.set(120, 300, sampleRate);
  for (let k = 0; k < out.length; k++) {
    b = 0.995 * b + 0.05 * (rand() * 2 - 1);
    const t = k / sampleRate;
    const gust = 0.6 + 0.4 * Math.sin(2 * Math.PI * 0.21 * t) * Math.sin(2 * Math.PI * 0.07 * t + 1);
    out[k] = lp.run(b) * gust;
  }
  return normalize(out, 0.5);
};

// Background noise for the theatre: murmur plus wind, equal rms.
export const background = (sampleRate: number, seconds = 6) => {
  const a = babble(sampleRate, seconds);
  const b = wind(sampleRate, seconds);
  const rms = (x: Float32Array) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);
  const g = rms(a) / Math.max(rms(b), 1e-9);
  const out = new Float32Array(a.length);
  for (let k = 0; k < a.length; k++) out[k] = a[k] + g * b[k];
  return normalize(out, 0.5);
};
