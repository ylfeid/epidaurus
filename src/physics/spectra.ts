// Signal processing for impulse responses: FFT, deconvolution, fractional-octave
// smoothing, spectrograms and the 2D → 3D spreading correction.
// Spectra use the e^{jωt} convention: X(ω) = Σ x(t)·e^{−jωt}.

export const nextPow2 = (n: number) => 2 ** Math.ceil(Math.log2(Math.max(n, 1)));

// In-place iterative radix-2 FFT. `inverse` uses e^{+jωt} and divides by N.
export const fft = (re: Float64Array, im: Float64Array, inverse = false) => {
  const n = re.length;
  if (n & (n - 1)) throw new Error('fft length must be a power of two');
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
  if (inverse) {
    for (let k = 0; k < n; k++) {
      re[k] /= n;
      im[k] /= n;
    }
  }
};

export interface Spectrum {
  re: Float64Array;
  im: Float64Array;
  df: number; // Hz per bin
}

// Spectrum of a real signal zero-padded to `size` (a power of two ≥ its length).
export const spectrum = (x: ArrayLike<number>, sampleRate: number, size = nextPow2(x.length)): Spectrum => {
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  for (let k = 0; k < Math.min(x.length, size); k++) re[k] = x[k];
  fft(re, im);
  return { re, im, df: sampleRate / size };
};

export const inverseReal = (s: Spectrum, length = s.re.length) => {
  const re = Float64Array.from(s.re);
  const im = Float64Array.from(s.im);
  fft(re, im, true);
  return re.subarray(0, length);
};

export const magnitude = (s: Spectrum, k: number) => Math.hypot(s.re[k], s.im[k]);

export const db = (v: number, floor = 1e-12) => 20 * Math.log10(Math.max(Math.abs(v), floor));

// Regularized spectral division Y/X: Y·X̄ / (|X|² + ε·max|X|²). Bins where the
// excitation has no energy come out near zero instead of blowing up.
export const divide = (y: Spectrum, x: Spectrum, epsilon = 1e-4): Spectrum => {
  const n = y.re.length;
  let peak = 0;
  for (let k = 0; k < n; k++) peak = Math.max(peak, x.re[k] * x.re[k] + x.im[k] * x.im[k]);
  const reg = epsilon * peak;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const d = x.re[k] * x.re[k] + x.im[k] * x.im[k] + reg;
    re[k] = (y.re[k] * x.re[k] + y.im[k] * x.im[k]) / d;
    im[k] = (y.im[k] * x.re[k] - y.re[k] * x.im[k]) / d;
  }
  return { re, im, df: y.df };
};

export const multiply = (a: Spectrum, b: Spectrum): Spectrum => {
  const n = a.re.length;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    re[k] = a.re[k] * b.re[k] - a.im[k] * b.im[k];
    im[k] = a.re[k] * b.im[k] + a.im[k] * b.re[k];
  }
  return { re, im, df: a.df };
};

// Linear convolution of two real signals, truncated to the length of `a`.
export const convolve = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  const size = nextPow2(a.length + b.length);
  const y = inverseReal(multiply(spectrum(a, 1, size), spectrum(b, 1, size)), a.length);
  return Float64Array.from(y);
};

// Hann-tapered tail so a truncated response doesn't ring in the spectrum.
export const taper = (x: Float64Array | Float32Array, fraction = 0.1) => {
  const out = Float64Array.from(x);
  const m = Math.max(1, Math.floor(x.length * fraction));
  for (let k = 0; k < m; k++) out[x.length - 1 - k] *= 0.5 - 0.5 * Math.cos((Math.PI * k) / m);
  return out;
};

// Band-limited impulse response from a recording and the injected signal.
// Above fMax the solver's dispersion error is large, so the response is rolled
// off with a raised-cosine over the last half octave.
export const impulseResponse = (recorded: ArrayLike<number>, signal: ArrayLike<number>, sampleRate: number, fMax: number) => {
  const size = nextPow2(recorded.length + signal.length);
  const h = divide(spectrum(recorded, sampleRate, size), spectrum(signal, sampleRate, size));
  const f0 = fMax / Math.SQRT2;
  for (let k = 0; k <= size / 2; k++) {
    const f = k * h.df;
    const g = f <= f0 ? 1 : f >= fMax ? 0 : 0.5 + 0.5 * Math.cos((Math.PI * (f - f0)) / (fMax - f0));
    h.re[k] *= g;
    h.im[k] *= g;
    if (k > 0 && k < size / 2) {
      h.re[size - k] = h.re[k];
      h.im[size - k] = -h.im[k];
    }
  }
  return inverseReal(h, recorded.length);
};

// ---------------------------------------------------------- 2D → 3D

// A 2D simulation is a line source: its free-field response falls off as 1/√r
// and carries a √(1/jω) spectral tilt. In the far field the 3D point-source
// response with the same source strength is
//   P₃(ω) = P₂(ω)·√(jω / (2π c r))
// (from the large-argument form of the Hankel function). Applied to a whole
// response, the √(jω) is a half-derivative filter and r is taken as the path
// length c·t of whatever arrives at time t, which is exact for the direct sound
// and for specular reflections and approximate for diffraction. `start` is the
// time of sample 0, measured from the source's emission.
export const lineToPoint = (h2: ArrayLike<number>, sampleRate: number, c: number, start = 0) => {
  const n = h2.length;
  const s = spectrum(h2, sampleRate, nextPow2(2 * n));
  const size = s.re.length;
  for (let k = 0; k <= size / 2; k++) {
    const w = 2 * Math.PI * k * s.df;
    // √(jω) = √ω·e^{jπ/4}
    const g = Math.sqrt(w);
    const gr = g * Math.SQRT1_2;
    const re = s.re[k] * gr - s.im[k] * gr;
    const im = s.re[k] * gr + s.im[k] * gr;
    s.re[k] = re;
    s.im[k] = im;
    if (k > 0 && k < size / 2) {
      s.re[size - k] = re;
      s.im[size - k] = -im;
    }
  }
  s.im[size / 2] = 0;
  const half = inverseReal(s, n);
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const r = c * (start + k / sampleRate);
    if (r <= 0) continue;
    out[k] = half[k] / Math.sqrt(2 * Math.PI * c * r);
  }
  return out;
};

// ---------------------------------------------------------- analysis

// Power in fractional-octave bands centred on 1000·2^(m/fraction) Hz.
export const bandCentres = (fLow: number, fHigh: number, fraction = 3) => {
  const out: number[] = [];
  const mLow = Math.ceil(fraction * Math.log2(fLow / 1000));
  const mHigh = Math.floor(fraction * Math.log2(fHigh / 1000));
  for (let m = mLow; m <= mHigh; m++) out.push(1000 * 2 ** (m / fraction));
  return out;
};

export const bandLevels = (s: Spectrum, centres: number[], fraction = 3) =>
  centres.map((fc) => {
    const lo = fc * 2 ** (-0.5 / fraction);
    const hi = fc * 2 ** (0.5 / fraction);
    let e = 0;
    let count = 0;
    for (let k = Math.ceil(lo / s.df); k <= Math.floor(hi / s.df) && k <= s.re.length / 2; k++) {
      e += s.re[k] * s.re[k] + s.im[k] * s.im[k];
      count++;
    }
    return count > 0 ? 10 * Math.log10(Math.max(e / count, 1e-30)) : NaN;
  });

// Magnitude in dB, smoothed over a ±1/(2·fraction) octave window, on a log grid.
export const smoothedResponse = (s: Spectrum, fLow: number, fHigh: number, points = 200, fraction = 6) => {
  const f = new Float64Array(points);
  const level = new Float64Array(points);
  for (let p = 0; p < points; p++) {
    const fc = fLow * (fHigh / fLow) ** (p / (points - 1));
    const lo = Math.max(1, Math.floor((fc * 2 ** (-0.5 / fraction)) / s.df));
    const hi = Math.max(lo, Math.ceil((fc * 2 ** (0.5 / fraction)) / s.df));
    let e = 0;
    for (let k = lo; k <= hi; k++) e += s.re[k] * s.re[k] + s.im[k] * s.im[k];
    f[p] = fc;
    level[p] = 10 * Math.log10(Math.max(e / (hi - lo + 1), 1e-30));
  }
  return { f, level };
};

// Short-time magnitude spectra (dB) with a Hann window: frames × bins.
export const spectrogram = (x: ArrayLike<number>, sampleRate: number, window = 256, hop = 64) => {
  const frames = Math.max(0, Math.floor((x.length - window) / hop) + 1);
  const bins = window / 2;
  const out = new Float32Array(frames * bins);
  const re = new Float64Array(window);
  const im = new Float64Array(window);
  for (let fr = 0; fr < frames; fr++) {
    for (let k = 0; k < window; k++) {
      re[k] = x[fr * hop + k] * (0.5 - 0.5 * Math.cos((2 * Math.PI * k) / window));
      im[k] = 0;
    }
    fft(re, im);
    for (let k = 0; k < bins; k++) out[fr * bins + k] = db(Math.hypot(re[k], im[k]));
  }
  return { data: out, frames, bins, df: sampleRate / window, dt: hop / sampleRate };
};

// Relative L2 error of `a` against reference `b` over a window.
export const relativeError = (a: ArrayLike<number>, b: ArrayLike<number>, from = 0, to = Math.min(a.length, b.length)) => {
  let num = 0;
  let den = 0;
  for (let k = from; k < to; k++) {
    num += (a[k] - b[k]) ** 2;
    den += b[k] ** 2;
  }
  return Math.sqrt(num / Math.max(den, 1e-300));
};
