// Room-acoustic analysis of recorded responses: transfer functions, level
// relative to free field, band levels, energy–time curves and clarity.
import { C0 } from './fdtd.ts';
import {
  divide,
  inverseReal,
  impulseResponse,
  lineToPoint,
  nextPow2,
  smoothedResponse,
  spectrum,
  type Spectrum,
} from './spectra.ts';

// ----------------------------------------------------------- Bessel J0, Y0

// Rational and asymptotic approximations from Numerical Recipes (2nd ed.,
// §6.5), accurate to about 1e-8.
export const besselJ0 = (x: number) => {
  const ax = Math.abs(x);
  if (ax < 8) {
    const y = x * x;
    const a = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456))));
    const b = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
    return a / b;
  }
  const z = 8 / ax;
  const y = z * z;
  const xx = ax - 0.785398164;
  const a = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  const b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
  return Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * a - z * Math.sin(xx) * b);
};

export const besselY0 = (x: number) => {
  if (x < 8) {
    const y = x * x;
    const a = -2957821389.0 + y * (7062834065.0 + y * (-512359803.6 + y * (10879881.29 + y * (-86327.92757 + y * 228.4622733))));
    const b = 40076544269.0 + y * (745249964.8 + y * (7189466.438 + y * (47447.2647 + y * (226.1030244 + y))));
    return a / b + 0.636619772 * besselJ0(x) * Math.log(x);
  }
  const z = 8 / x;
  const y = z * z;
  const xx = x - 0.785398164;
  const a = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  const b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
  return Math.sqrt(0.636619772 / x) * (Math.sin(xx) * a + z * Math.cos(xx) * b);
};

// |H| of the soft-source transfer function in free 2D space at distance r:
// H = P/S = (Δx²/Δt)·jω·G(ω) with G = (−j/4c²)·H₀⁽²⁾(kr), so
// |H| = (Δx²/Δt)·ω·|H₀⁽²⁾(kr)| / (4c²).
export const freeFieldMagnitude = (f: number, r: number, dx: number, dt: number, c = C0) => {
  const w = 2 * Math.PI * f;
  const kr = (w * r) / c;
  return ((dx * dx) / dt) * w * Math.hypot(besselJ0(kr), besselY0(kr)) / (4 * c * c);
};

// ------------------------------------------------------------- responses

export interface Recording {
  signal: Float32Array; // injected per step
  data: Float64Array; // pressure at the probe per step
  fs: number; // 1/Δt
  dx: number;
}

export const transfer = (rec: Recording): Spectrum => {
  const size = nextPow2(rec.data.length + rec.signal.length);
  return divide(spectrum(rec.data, rec.fs, size), spectrum(rec.signal, rec.fs, size), 1e-6);
};

// Level of the response relative to the free field at the direct distance r,
// smoothed in fractional octaves: the excess attenuation, in dB. In 2D and in
// 3D the geometric spreading divides out, so this is the quantity that carries
// over from the simulation to the real theatre.
export const levelReFreeField = (rec: Recording, r: number, fLow: number, fHigh: number, points = 160, fraction = 6) => {
  const h = transfer(rec);
  const s = smoothedResponse(h, fLow, fHigh, points, fraction);
  const dt = 1 / rec.fs;
  const level = s.level.map((l, k) => l - 20 * Math.log10(freeFieldMagnitude(s.f[k], r, rec.dx, dt)));
  return { f: s.f, level };
};

// Mean of a smoothed level curve over a band.
export const bandMean = (curve: { f: ArrayLike<number>; level: ArrayLike<number> }, lo: number, hi: number) => {
  let sum = 0;
  let n = 0;
  for (let k = 0; k < curve.f.length; k++) {
    if (curve.f[k] >= lo && curve.f[k] <= hi) {
      sum += 10 ** (curve.level[k] / 10);
      n++;
    }
  }
  return n ? 10 * Math.log10(sum / n) : NaN;
};

// Point-source impulse response (2D → 3D corrected), band-limited to fMax.
// Sample k is at lag (k + ½)Δt because the source injects mid-step.
export const pointResponse = (rec: Recording, fMax: number) => {
  const h2 = impulseResponse(rec.data, rec.signal, rec.fs, fMax);
  return lineToPoint(h2, rec.fs, C0, 0.5 / rec.fs);
};

// Energy–time curve in dB re its peak, in windows of `window` seconds.
export const energyTime = (h: ArrayLike<number>, fs: number, window = 0.002) => {
  const m = Math.max(1, Math.round(window * fs));
  const n = Math.floor(h.length / m);
  const t = new Float64Array(n);
  const e = new Float64Array(n);
  let peak = 0;
  for (let k = 0; k < n; k++) {
    let s = 0;
    for (let i = k * m; i < (k + 1) * m; i++) s += h[i] * h[i];
    e[k] = s;
    peak = Math.max(peak, s);
    t[k] = ((k + 0.5) * m) / fs;
  }
  return { t, level: Array.from(e, (v) => 10 * Math.log10(Math.max(v / peak, 1e-12))) };
};

// Clarity C50: early (first 50 ms after the direct sound) to late energy, dB.
// Only meaningful while the recording outlasts the response.
export const clarity = (h: ArrayLike<number>, fs: number, ms = 50) => {
  let arrival = 0;
  let peak = 0;
  for (let k = 0; k < h.length; k++) {
    if (Math.abs(h[k]) > peak) {
      peak = Math.abs(h[k]);
      arrival = k;
    }
  }
  // The direct sound starts a little before its peak.
  const start = Math.max(0, arrival - Math.round(0.002 * fs));
  const split = start + Math.round((ms / 1000) * fs);
  let early = 0;
  let late = 0;
  for (let k = start; k < h.length; k++) {
    if (k < split) early += h[k] * h[k];
    else late += h[k] * h[k];
  }
  return 10 * Math.log10(early / Math.max(late, 1e-30));
};

// Impulse response for listening, from a 2D recording: the 2D → 3D correction
// combined with the source's time derivative, so the free field gives
// h(t) = δ(t − r/c)·(r_ref/r), a unit impulse at r_ref = 10 m.
//
// The recording is p = (Δx²/Δt)·jω·G·S, a mass-rate source. The 3D far-field
// equivalent is P₃ = P₂·√(jω/(2πcr)) = (Δx²/Δt)·jω·e^{−jkr}/(4πc²r), so
// dividing by jω and by (Δx²/Δt)/(4πc²) leaves e^{−jkr}/r. Applied to the whole
// response: multiply by (jω)^{−½} (a half-integrator, high-passed at 30 Hz to
// keep it finite), then weight each sample by 1/√(2πc·r) with r = c·t.
export const REFERENCE_DISTANCE = 10;

export const listeningResponse = (rec: Recording, fMax: number) => {
  const h2 = impulseResponse(rec.data, rec.signal, rec.fs, fMax);
  const n = h2.length;
  const s = spectrum(h2, rec.fs, nextPow2(2 * n));
  const size = s.re.length;
  const fc = 30;
  for (let k = 0; k <= size / 2; k++) {
    const f = k * s.df;
    const w = 2 * Math.PI * f;
    // (jω)^{−½} = ω^{−½}·e^{−jπ/4}; a 2nd-order high-pass shape below fc.
    const hp = f > 0 ? (f / fc) ** 2 / (1 + (f / fc) ** 2) : 0;
    const g = f > 0 ? hp / Math.sqrt(w) : 0;
    const gr = g * Math.SQRT1_2;
    const re = s.re[k] * gr + s.im[k] * gr;
    const im = s.im[k] * gr - s.re[k] * gr;
    s.re[k] = re;
    s.im[k] = im;
    if (k > 0 && k < size / 2) {
      s.re[size - k] = re;
      s.im[size - k] = -im;
    }
  }
  s.im[size / 2] = 0;
  const half = inverseReal(s, n);
  const scale = (4 * Math.PI * C0 * C0 * REFERENCE_DISTANCE) / ((rec.dx * rec.dx) * rec.fs);
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const r = C0 * ((k + 0.5) / rec.fs);
    out[k] = (scale * half[k]) / Math.sqrt(2 * Math.PI * C0 * r);
  }
  return out;
};

// Band-limited resampling by windowed-sinc interpolation (the response is
// already band-limited well below both Nyquist frequencies).
export const resample = (x: ArrayLike<number>, fsIn: number, fsOut: number, taps = 24) => {
  const n = Math.floor((x.length * fsOut) / fsIn);
  const out = new Float32Array(n);
  const ratio = fsIn / fsOut;
  const cutoff = Math.min(1, 1 / ratio);
  for (let m = 0; m < n; m++) {
    const t = m * ratio;
    const i0 = Math.floor(t);
    let acc = 0;
    for (let i = i0 - taps + 1; i <= i0 + taps; i++) {
      if (i < 0 || i >= x.length) continue;
      const d = t - i;
      const arg = Math.PI * d * cutoff;
      const sinc = Math.abs(arg) < 1e-9 ? 1 : Math.sin(arg) / arg;
      const win = 0.5 + 0.5 * Math.cos((Math.PI * d) / taps);
      acc += x[i] * sinc * win * cutoff;
    }
    out[m] = acc;
  }
  return out;
};
