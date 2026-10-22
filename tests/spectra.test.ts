// Checks the FFT, deconvolution, band analysis and the 2D → 3D correction.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  bandCentres,
  convolve,
  fft,
  impulseResponse,
  lineToPoint,
  relativeError,
  smoothedResponse,
  spectrum,
} from '../src/physics/spectra.ts';
import { gaussianPulse, lineSourcePressure, pointSourcePressure } from '../src/physics/analytic.ts';

const close = (a: number, b: number, tol: number, msg?: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b} ± ${tol}, got ${a}`);

test('FFT round trip and a known transform', () => {
  const n = 64;
  const re = Float64Array.from({ length: n }, (_, k) => Math.cos((2 * Math.PI * 5 * k) / n) + 0.25);
  const im = new Float64Array(n);
  const orig = Float64Array.from(re);
  fft(re, im);
  close(re[0], 0.25 * n, 1e-9);
  close(re[5], n / 2, 1e-9);
  close(re[n - 5], n / 2, 1e-9);
  close(Math.hypot(re[7], im[7]), 0, 1e-9);
  fft(re, im, true);
  for (let k = 0; k < n; k++) close(re[k], orig[k], 1e-12);
});

test('deconvolution recovers a known impulse response', () => {
  const h = new Float64Array(400);
  h[30] = 1;
  h[90] = -0.5;
  h[200] = 0.25;
  const pulse = gaussianPulse(2000);
  const fs = 20000;
  const s = Float64Array.from({ length: 200 }, (_, n) => pulse.value(n / fs));
  const y = convolve(Float64Array.from({ length: 600 }, (_, n) => (n < 400 ? h[n] : 0)), s);
  const est = impulseResponse(y, s, fs, fs / 2);
  // Within the pulse's band the estimate is exact: convolving it back gives y.
  const err = relativeError(convolve(est, s), y);
  assert.ok(err < 1e-2, `error ${err}`);
  let arg = 0;
  for (let k = 0; k < est.length; k++) if (Math.abs(est[k]) > Math.abs(est[arg])) arg = k;
  assert.equal(arg, 30);
});

test('third-octave centres', () => {
  const c = bandCentres(90, 5000);
  close(c[0], 99.21, 0.01); // base-2 centre of the nominal 100 Hz band
  assert.ok(c.some((f) => Math.abs(f - 1000) < 1e-9));
  close(c[c.length - 1], 4000, 1e-9);
});

test('smoothed response of a flat spectrum is flat', () => {
  const x = new Float64Array(1024);
  x[0] = 1;
  const { level } = smoothedResponse(spectrum(x, 1000), 10, 400, 50);
  for (const v of level) close(v, 0, 1e-9);
});

test('2D → 3D correction maps the line-source Green’s function to 1/r', () => {
  // Analytic 2D response sampled finely, corrected, compared with the 3D one.
  const fs = 96000;
  const dx = 0.02;
  const dt = 1 / fs;
  const pulse = gaussianPulse(1500);
  const r = 20;
  const n = 8192;
  const h2 = Float64Array.from({ length: n }, (_, k) => lineSourcePressure(pulse.derivative, pulse.support, r, k * dt, dx, dt));
  const h3 = lineToPoint(h2, fs, 343);
  const exact = Float64Array.from({ length: n }, (_, k) => pointSourcePressure(pulse.derivative, r, k * dt, dx, dt));
  const err = relativeError(h3, exact, 0, Math.round(((r / 343) * 1.2) * fs));
  assert.ok(err < 0.05, `error ${err}`);
});
