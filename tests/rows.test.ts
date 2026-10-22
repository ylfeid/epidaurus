// Checks the seat-row studies (Bloch cell, strip) and the listening pipeline.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { blochSpectrum, buildStrip, defaultBloch, foldedSoundLine, gratingMarks, period } from '../src/physics/rows.ts';
import { listeningResponse, levelReFreeField, resample } from '../src/physics/acoustics.ts';
import { CpuFdtd, emptyGrid, cellIndex, maxFrequency, timeStep, C0 } from '../src/physics/fdtd.ts';
import { sampleSignal, zeroMassPulse } from '../src/physics/analytic.ts';
import { spectrum } from '../src/physics/spectra.ts';
import { STONE_ID } from '../src/physics/theatre.ts';

const close = (a: number, b: number, tol: number, msg?: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b} ± ${tol}, got ${a}`);

const shape = { riser: 0.35, tread: 0.75 };

test('grating frequencies', () => {
  const d = period(shape);
  close(d, Math.hypot(0.35, 0.75), 1e-12);
  const m = gratingMarks(shape, 0);
  close(m.backwardOnset, C0 / (2 * d), 1e-9);
  close(m.bragg, C0 / (2 * d), 1e-9);
  close(m.quarterWave, C0 / 1.4, 1e-9);
  // Folded sound line: the m = 0 branch reaches c/2d at the zone edge.
  const lines = foldedSoundLine(d, 1000);
  close(lines[0].f[lines[0].f.length - 1], C0 / (2 * d), 1e-9);
});

test('Bloch cell: the guided wave is slower than sound and stops below c/2d', () => {
  const o = defaultBloch(shape);
  const d = period(shape);
  // Near the zone edge, the strongest mode sits below the sound line and below c/2d.
  const phi = 0.94 * Math.PI;
  const { power, df } = blochSpectrum(o, phi);
  let best = 0;
  for (let k = 2; k * df < 400; k++) if (power[k] > power[best]) best = k;
  const f = best * df;
  const soundLine = (C0 * phi) / (2 * Math.PI * d);
  assert.ok(f < soundLine, `mode ${f} Hz should be below the sound line ${soundLine} Hz`);
  assert.ok(f > 150 && f < C0 / (2 * d), `mode ${f} Hz`);
});

test('strip: rows, lead-in and wavefront are where they should be', () => {
  const s = buildStrip({ shape, dx: 0.05, rows: 10, theta: 5, smooth: false });
  const smooth = buildStrip({ shape, dx: 0.05, rows: 10, theta: 5, smooth: true });
  assert.equal(s.probes.length, 10);
  // Probes are in air in both; sources only in air.
  for (const k of s.probes) {
    assert.equal(s.grid.cells[k], 0);
    assert.equal(smooth.grid.cells[k], 0);
  }
  let sources = 0;
  s.source.weights.forEach((w, k) => {
    if (w > 0) {
      sources++;
      assert.notEqual(s.grid.cells[k], STONE_ID);
    }
  });
  assert.ok(sources > 50);
  // The zero-mass source injects nothing net.
  close(s.source.signal.reduce((a, b) => a + b, 0), 0, 1e-3);
});

test('zero-mass source gives the same transfer function', () => {
  const dx = 0.05;
  const pml = 24;
  const n = 220 + 2 * pml;
  const grid = emptyGrid(n, n, dx, pml);
  const dt = timeStep(dx);
  const fMax = maxFrequency(dx, 8);
  const steps = 900;
  const sim = new CpuFdtd(grid);
  const weights = new Float32Array(n * n);
  const c = Math.floor(n / 2);
  weights[cellIndex(grid, c - 60, c)] = 1;
  const signal = sampleSignal(zeroMassPulse(fMax), dt, steps);
  sim.setSource({ weights, signal });
  const rec = sim.run(steps, [cellIndex(grid, c + 60, c + 30)]);
  const r = Math.hypot(120, 30) * dx;
  const curve = levelReFreeField({ signal, data: Float64Array.from(rec), fs: 1 / dt, dx }, r, 80, fMax / 2, 30);
  for (const l of curve.level) close(l, 0, 0.5);
});

test('listening response is a unit impulse at 10 m in free field', () => {
  const dx = 0.05;
  const pml = 24;
  const n = 300;
  const grid = emptyGrid(n, n, dx, pml);
  const dt = timeStep(dx);
  const fMax = maxFrequency(dx, 8);
  const steps = 1200;
  const sim = new CpuFdtd(grid);
  const weights = new Float32Array(n * n);
  weights[cellIndex(grid, 40, 150)] = 1;
  const signal = sampleSignal(zeroMassPulse(fMax), dt, steps);
  sim.setSource({ weights, signal });
  const rec = sim.run(steps, [cellIndex(grid, 240, 150)]); // 10 m away
  const h = listeningResponse({ signal, data: Float64Array.from(rec), fs: 1 / dt, dx }, fMax);
  const s = spectrum(h, 1 / dt);
  for (const f of [150, 250, 400, 550]) {
    const k = Math.round(f / s.df);
    close(Math.hypot(s.re[k], s.im[k]), 1, 0.06, `${f} Hz`);
  }
  let peak = 0;
  let at = 0;
  h.forEach((v, k) => {
    if (Math.abs(v) > peak) [peak, at] = [Math.abs(v), k];
  });
  close((at + 0.5) * dt * C0, 10, 0.15);
});

test('resampling keeps a band-limited tone', () => {
  const fsIn = 28583;
  const fsOut = 48000;
  const x = Float64Array.from({ length: 4000 }, (_, k) => Math.sin((2 * Math.PI * 440 * k) / fsIn));
  const y = resample(x, fsIn, fsOut);
  close(y.length, Math.floor((4000 * fsOut) / fsIn), 0);
  for (let m = 200; m < y.length - 200; m += 97) close(y[m], Math.sin((2 * Math.PI * 440 * m) / fsOut), 2e-3);
});
