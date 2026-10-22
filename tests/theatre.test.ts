// Checks the theatre profile against its sources, the three variants, and the
// free-field normalization the spectra rely on.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  AUDIENCE_ID,
  DIMENSIONS,
  EAR_HEIGHT,
  STONE_ID,
  build,
  profile,
  seat,
  smoothHeight,
  steppedHeight,
  toCell,
  type TheatreOptions,
} from '../src/physics/theatre.ts';
import { besselJ0, besselY0, freeFieldMagnitude, levelReFreeField } from '../src/physics/acoustics.ts';
import { CpuFdtd, emptyGrid, cellIndex, maxFrequency, timeStep } from '../src/physics/fdtd.ts';
import { gaussianPulse, sampleSignal } from '../src/physics/analytic.ts';

const close = (a: number, b: number, tol: number, msg?: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b} ± ${tol}, got ${a}`);

const rindel = DIMENSIONS[0];
const options = (dx: number, extra: Partial<TheatreOptions> = {}): TheatreOptions => ({
  dims: rindel,
  dx,
  proskenion: false,
  lowerOnly: false,
  ...extra,
});

test('profile follows the sources', () => {
  const p = profile(options(0.01));
  assert.equal(p.rows.length, 55);
  close(p.orchestraEdge, 10.15, 1e-9);
  close(p.firstRow, 12.25, 1e-9); // Dörpfeld's 2.10 m passage; Rindel's first-row diameter is 24.6 m
  close(p.treadLower, 0.75, 1e-9);
  close(p.riserLower, 0.35, 1e-9);
  // Mean riser over all 55 rows is Rindel's phase-2 0.38 m (to the 1 cm grid).
  close(p.topHeight / 55, 0.38, 0.002);
  close(p.diazoma[1] - p.diazoma[0], 1.82, 1e-9);
  // Overall: about 120 m across and 22–24 m high (KCL THEATRON: 120 m, 24 m drop).
  close(2 * p.top, 115, 6);
  assert.ok(p.topHeight > 20 && p.topHeight < 24);
});

test('rows snap to whole cells', () => {
  for (const dx of [0.01, 0.02, 0.025]) {
    const p = profile(options(dx));
    for (const r of p.rows) {
      close((r.x0 / dx) % 1 === 0 ? 0 : Math.min((r.x0 / dx) % 1, 1 - ((r.x0 / dx) % 1)), 0, 1e-6);
      close(Math.min((r.y / dx) % 1, 1 - ((r.y / dx) % 1)), 0, 1e-6);
    }
  }
});

test('smooth slope passes through every tread centre', () => {
  const p = profile(options(0.02));
  for (const r of p.rows.slice(1, -1)) {
    close(smoothHeight(p, (r.x0 + r.x1) / 2), r.y, 1e-9);
    assert.equal(steppedHeight(p, (r.x0 + r.x1) / 2), r.y);
  }
  // Flat orchestra and diazoma in both.
  assert.equal(smoothHeight(p, 0), 0);
  close(smoothHeight(p, (p.diazoma[0] + p.diazoma[1]) / 2), p.rows[33].y, 1e-9);
});

test('variants rasterize as intended', () => {
  const o = options(0.05, { lowerOnly: true });
  const stepped = build(o, 'stepped');
  const smooth = build(o, 'smooth');
  const audience = build(o, 'audience');
  const p = stepped.profile;
  const count = (cells: Uint8Array, id: number) => cells.reduce((s, c) => s + (c === id ? 1 : 0), 0);
  // Same amount of stone on average: the smooth slope is the steps' mean surface.
  const a = count(stepped.grid.cells, STONE_ID);
  const b = count(smooth.grid.cells, STONE_ID);
  assert.ok(Math.abs(a - b) / a < 0.01, `stone ${a} vs ${b}`);
  assert.equal(count(stepped.grid.cells, AUDIENCE_ID), 0);
  assert.ok(count(audience.grid.cells, AUDIENCE_ID) > 0);
  // Ears are in air (or in the audience layer), never in stone.
  for (const r of p.rows) {
    const s = seat(p, r.n);
    close(s.y - r.y, EAR_HEIGHT, 1e-9);
    assert.notEqual(stepped.grid.cells[toCell(stepped, s.x, s.y)], STONE_ID);
    assert.notEqual(smooth.grid.cells[toCell(smooth, s.x, s.y)], STONE_ID);
  }
  // A cell just above a tread centre is stone in neither, below it in both.
  const r = p.rows[10];
  const xc = (r.x0 + r.x1) / 2;
  assert.equal(stepped.grid.cells[toCell(stepped, xc, r.y - 0.03)], STONE_ID);
  assert.equal(stepped.grid.cells[toCell(stepped, xc, r.y + 0.03)], 0);
});

test('proskenion adds a 3.53 m block on the stage side', () => {
  const o = options(0.05, { proskenion: true, lowerOnly: true });
  const l = build(o, 'stepped');
  const x = -l.profile.orchestraEdge - 1;
  assert.equal(l.grid.cells[toCell(l, x, 3.4)], STONE_ID);
  assert.equal(l.grid.cells[toCell(l, x, 3.7)], 0);
});

test('Bessel functions', () => {
  close(besselJ0(0), 1, 1e-8);
  close(besselJ0(2.404825557695773), 0, 1e-7);
  close(besselY0(1), 0.088256964215677, 1e-7);
  close(besselJ0(10), -0.245935764451348, 1e-7);
  close(besselY0(10), 0.055671167283599, 1e-7);
});

test('a free-field run is 0 dB re free field', () => {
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
  const signal = sampleSignal(gaussianPulse(fMax).value, dt, steps);
  sim.setSource({ weights, signal });
  const probe = cellIndex(grid, c + 60, c + 30);
  const rec = sim.run(steps, [probe]);
  const r = Math.hypot(120, 30) * dx;
  const curve = levelReFreeField({ signal, data: Float64Array.from(rec), fs: 1 / dt, dx }, r, 60, fMax / 2, 40);
  for (const l of curve.level) close(l, 0, 0.5);
  // And the magnitude itself falls as 1/√r in the far field.
  const ratio = freeFieldMagnitude(500, 40, dx, dt) / freeFieldMagnitude(500, 10, dx, dt);
  close(ratio, 0.5, 0.01);
});
