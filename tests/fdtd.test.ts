// Checks the CPU reference solver: stability, conservation, passivity and the
// periodic wrap, all of which the shader inherits.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  C0,
  CpuFdtd,
  RIGID,
  cellIndex,
  emptyGrid,
  impedanceCoefficients,
  numericalWavenumber,
  pmlProfile,
  timeStep,
  type GridSpec,
} from '../src/physics/fdtd.ts';
import { gaussianPulse, sampleSignal } from '../src/physics/analytic.ts';
import { RINDEL_STONE, fitSolid } from '../src/physics/materials.ts';

const pulseInto = (grid: GridSpec, k: number, steps: number, fMax = 800) => {
  const sim = new CpuFdtd(grid);
  const weights = new Float32Array(grid.nx * grid.ny);
  weights[k] = 1;
  sim.setSource({ weights, signal: sampleSignal(gaussianPulse(fMax).value, sim.dt, steps) });
  return sim;
};

test('time step sits inside the 2D CFL limit', () => {
  const dx = 0.02;
  assert.ok((C0 * timeStep(dx)) / dx < 1 / Math.SQRT2);
});

test('closed rigid box conserves energy once the source stops', () => {
  const grid = emptyGrid(60, 50, 0.05, 0);
  const sim = pulseInto(grid, cellIndex(grid, 20, 20), 120);
  for (let n = 0; n < 120; n++) sim.step();
  const e0 = sim.energy();
  let lo = e0;
  let hi = e0;
  for (let n = 0; n < 3000; n++) {
    sim.step();
    const e = sim.energy();
    lo = Math.min(lo, e);
    hi = Math.max(hi, e);
  }
  assert.ok(hi / e0 < 1 + 1e-9 && lo / e0 > 1 - 1e-9, `energy drifted to [${lo / e0}, ${hi / e0}]`);
});

test('a Courant number above 1/√2 blows up', () => {
  const grid = emptyGrid(40, 40, 0.05, 0);
  const sim = new CpuFdtd(grid, 0.75);
  sim.px[cellIndex(grid, 20, 20)] = 1;
  for (let n = 0; n < 400; n++) sim.step();
  let m = 0;
  for (let k = 0; k < sim.n; k++) m = Math.max(m, Math.abs(sim.pressure(k)));
  assert.ok(m > 1e6, `peak ${m}`);
});

test('impedance walls only take energy out', () => {
  // A resistive wall dissipates at every step. A wall with stiffness or mass
  // stores some energy and gives it back, so for those only the envelope is
  // checked: never above the starting energy, and lower at the end.
  const stone = fitSolid(RINDEL_STONE).material;
  const tests = [
    { mat: { kind: 'solid', r: 600, m: 0, k: 0 } as const, monotone: true },
    { mat: stone, monotone: false },
    { mat: { kind: 'solid', r: 300, m: 2, k: 5e6 } as const, monotone: false },
  ];
  for (const { mat, monotone } of tests) {
    const grid = emptyGrid(50, 40, 0.05, 0);
    grid.materials = [grid.materials[0], mat];
    for (let i = 0; i < 50; i++) grid.cells[cellIndex(grid, i, 0)] = 1;
    for (let j = 0; j < 40; j++) grid.cells[cellIndex(grid, 0, j)] = 1;
    const sim = pulseInto(grid, cellIndex(grid, 25, 20), 120);
    for (let n = 0; n < 120; n++) sim.step();
    const start = sim.energy();
    let prev = start;
    for (let n = 0; n < 3000; n++) {
      sim.step();
      const e = sim.energy();
      if (monotone) assert.ok(e <= prev + 1e-12 * start, `energy rose from ${prev} to ${e} at step ${n}`);
      assert.ok(e <= start * (1 + 1e-6), `energy ${e} above the start ${start}`);
      prev = e;
    }
    assert.ok(prev < 0.99 * start, 'a lossy wall should absorb something');
  }
});

test('impedance update coefficients have |a| < 1', () => {
  for (const [r, m, k] of [
    [1e3, 0, 0],
    [1e5, 0, 1e8],
    [10, 5, 0],
  ]) {
    const c = impedanceCoefficients(r, m, k, 1e-5, 0.02);
    assert.ok(Math.abs(c.a) < 1 && c.b > 0);
  }
});

test('PML is zero in the interior and grows towards the edge', () => {
  const { centre, face } = pmlProfile(100, 20, 10, 0.02);
  assert.equal(centre[50], 0);
  assert.ok(centre[0] > centre[10] && centre[10] > 0);
  assert.ok(face[99] > face[95] && face[95] > 0);
  assert.equal(face[19], 0);
});

test('periodic wrap with a vertical shift is seamless', () => {
  // A staircase domain with no solids: periodic in x with shift, rigid top and
  // bottom. A pulse crossing the seam must not lose or gain energy.
  const grid = emptyGrid(30, 80, 0.05, 0);
  grid.periodic = { shift: 7 };
  const sim = pulseInto(grid, cellIndex(grid, 28, 40), 120);
  for (let n = 0; n < 120; n++) sim.step();
  const e0 = sim.energy();
  for (let n = 0; n < 600; n++) sim.step();
  const e1 = sim.energy();
  assert.ok(Math.abs(e1 / e0 - 1) < 0.02, `energy ratio ${e1 / e0}`);
});

test('numerical phase velocity matches the dispersion relation', () => {
  // A plane wave in a 1D duct (periodic sides): time of flight between two
  // probes, at a single frequency via a long tone burst.
  const dx = 0.05;
  const grid = emptyGrid(900, 2, dx, { left: 40, right: 40, bottom: 0, top: 0 });
  const sim = new CpuFdtd(grid);
  const f = 500;
  const steps = 2600;
  const signal = new Float32Array(steps);
  const w = 2 * Math.PI * f;
  for (let n = 0; n < steps; n++) {
    const t = (n + 0.5) * sim.dt;
    const env = Math.min(1, t / 0.01);
    signal[n] = env * Math.sin(w * t) * 1e-3;
  }
  const weights = new Float32Array(grid.nx * grid.ny);
  weights[cellIndex(grid, 60, 0)] = weights[cellIndex(grid, 60, 1)] = 1;
  sim.setSource({ weights, signal });
  const a = cellIndex(grid, 200, 0);
  const b = cellIndex(grid, 700, 0);
  const rec = sim.run(steps, [a, b]);
  // Phase of each probe over the last 400 steps by projection on the carrier.
  const phase = (q: number) => {
    let re = 0;
    let im = 0;
    for (let n = steps - 400; n < steps; n++) {
      const t = (n + 1) * sim.dt;
      re += rec[2 * n + q] * Math.cos(w * t);
      im -= rec[2 * n + q] * Math.sin(w * t);
    }
    return Math.atan2(im, re);
  };
  let dphi = phase(0) - phase(1);
  const k = numericalWavenumber(w, dx, sim.dt);
  const expected = k * 500 * dx;
  dphi += 2 * Math.PI * Math.round((expected - dphi) / (2 * Math.PI));
  assert.ok(Math.abs(dphi - expected) < 0.01, `phase ${dphi} vs ${expected}`);
  assert.ok(k > w / C0, 'the scheme is slower than c along the axes');
});

test('rigid material and the outer wall behave the same', () => {
  // Same box twice: once with the grid edge as the floor, once one row taller
  // with a row of rigid cells as the floor and everything shifted up.
  const run = (dj: number) => {
    const grid = emptyGrid(40, 40 + dj, 0.05, 0);
    if (dj) {
      grid.materials = [grid.materials[0], RIGID];
      for (let i = 0; i < 40; i++) grid.cells[cellIndex(grid, i, 0)] = 1;
    }
    const sim = pulseInto(grid, cellIndex(grid, 20, 10 + dj), 300);
    return sim.run(300, [cellIndex(grid, 30, 3 + dj)]);
  };
  const a = run(0);
  const b = run(1);
  for (let n = 0; n < a.length; n++) assert.ok(Math.abs(a[n] - b[n]) <= 1e-6 * Math.max(1e-6, Math.abs(a[n])));
});

test('a porous layer on stone steps stays stable', () => {
  // The audience fit (φ ≈ 0.23) filling the corner of a stone step: porous
  // cells against stone on two sides, which is unstable unless the impedance
  // faces use the porous density ρ/φ.
  const grid = emptyGrid(80, 60, 0.02, 10);
  grid.materials = [grid.materials[0], { kind: 'fluid', resistivity: 44000, porosity: 0.23 }, { kind: 'solid', r: 6e4, m: 0, k: 8e7 }];
  for (let j = 0; j < 60; j++) {
    for (let i = 0; i < 80; i++) {
      // A step up at i = 40 (stone), porous 15 cells deep on both treads.
      const k = cellIndex(grid, i, j);
      if (j < 15 || (i >= 40 && j < 33)) grid.cells[k] = 2;
      else if (j < (i < 40 ? 30 : 48)) grid.cells[k] = 1;
    }
  }
  const sim = pulseInto(grid, cellIndex(grid, 40, 45), 200, 2000);
  for (let n = 0; n < 4000; n++) sim.step();
  let m = 0;
  for (let k = 0; k < sim.n; k++) m = Math.max(m, Math.abs(sim.pressure(k)));
  assert.ok(Number.isFinite(m) && m < 1, `peak ${m}`);
});
