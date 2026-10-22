// Closed-form references for the validation cases.
import { C0 } from './fdtd.ts';

// Source pulse: the time derivative of a Gaussian would be the radiated
// pressure, so the injected signal is the Gaussian itself,
//   s(t) = A·exp(−((t − t₀)/τ)²),
// with τ set so the radiated spectrum (∝ f·exp(−(πfτ)²)) is 40 dB down at fMax.
export const gaussianPulse = (fMax: number, amplitude = 1) => {
  const tau = Math.sqrt(Math.log(1e4)) / (Math.PI * fMax);
  const t0 = 4 * tau;
  return {
    tau,
    t0,
    // Interval outside which the pulse and its derivative are below 1e-7.
    support: [0, 2 * t0] as [number, number],
    value: (t: number) => amplitude * Math.exp(-(((t - t0) / tau) ** 2)),
    derivative: (t: number) => ((-2 * amplitude * (t - t0)) / (tau * tau)) * Math.exp(-(((t - t0) / tau) ** 2)),
  };
};

// The pulse's derivative, scaled to the same peak order: a source with no net
// mass. A mass-injecting 2D source leaves a pressure tail decaying only as 1/t,
// which a finite recording would cut off; this one's tail falls as 1/t².
export const zeroMassPulse = (fMax: number) => {
  const g = gaussianPulse(fMax);
  return (t: number) => g.derivative(t) * g.tau * Math.sqrt(Math.E / 2);
};

// Samples s((n + ½)Δt): step n injects the source over [nΔt, (n + 1)Δt].
export const sampleSignal = (s: (t: number) => number, dt: number, steps: number) => {
  const out = new Float32Array(steps);
  for (let n = 0; n < steps; n++) out[n] = s((n + 0.5) * dt);
  return out;
};

// Free-field pressure at distance r from a 2D soft source. Adding s(t) to one
// cell's pressure each step is a mass source q = s·Δx²/Δt in ∂p/∂t, so
//   p(r, t) = (Δx²/Δt)·∫ G(r, τ) ṡ(t − τ) dτ,   G = H(ct − r) / (2πc·√(c²τ² − r²)).
// With τ = (r/c)·cosh u the inverse-square-root singularity cancels:
//   p(r, t) = (Δx²/Δt)/(2πc²) · ∫₀^{acosh(ct/r)} ṡ(t − (r/c)·cosh u) du.
// `support` bounds the arguments where ṡ is non-zero, so the quadrature only
// covers the u that contribute.
export const lineSourcePressure = (
  sDot: (t: number) => number,
  support: [number, number],
  r: number,
  t: number,
  dx: number,
  dt: number,
  c = C0,
  steps = 400,
) => {
  if (c * t <= r) return 0;
  const u = (arg: number) => Math.acosh(Math.max(1, (c * (t - arg)) / r));
  const lo = u(support[1]);
  const hi = u(Math.max(support[0], 0));
  if (hi <= lo) return 0;
  // Composite Simpson's rule on [lo, hi].
  const m = steps + (steps % 2);
  const h = (hi - lo) / m;
  let sum = 0;
  for (let k = 0; k <= m; k++) {
    const w = k === 0 || k === m ? 1 : k % 2 ? 4 : 2;
    sum += w * sDot(t - (r / c) * Math.cosh(lo + k * h));
  }
  return ((dx * dx) / dt / (2 * Math.PI * c * c)) * ((sum * h) / 3);
};

// The same source strength in 3D: p = q̇(t − r/c)/(4πc²r), with q = s·Δx²/Δt.
export const pointSourcePressure = (sDot: (t: number) => number, r: number, t: number, dx: number, dt: number, c = C0) =>
  ((dx * dx) / dt) * (sDot(t - r / c) / (4 * Math.PI * c * c * r));

// Propagating diffraction orders of a grating with period d at normal
// incidence: sin θ_m = m·c/(f·d), |m| ≤ f·d/c. The first non-specular order
// appears at f = c/d (the Rayleigh–Wood frequency).
export const gratingOrders = (f: number, d: number, c = C0) => {
  const out: { m: number; theta: number }[] = [];
  const mMax = Math.floor((f * d) / c);
  for (let m = -mMax; m <= mMax; m++) out.push({ m, theta: Math.asin((m * c) / (f * d)) });
  return out;
};

export const woodFrequency = (d: number, c = C0) => c / d;

// Bragg backscatter from a periodic surface: a wave travelling along the
// surface direction with period d is reflected back on itself at f = m·c/(2d).
export const braggFrequency = (d: number, m = 1, c = C0) => (m * c) / (2 * d);
