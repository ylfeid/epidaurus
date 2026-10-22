// Checks the impedance model, absorption formulas and the fits to Rindel's table.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Z0 } from '../src/physics/fdtd.ts';
import { cx } from '../src/physics/complex.ts';
import {
  AUDIENCE_HEIGHT,
  MAX_EFFECTIVE_RESISTIVITY,
  OCTAVES,
  RINDEL_AUDIENCE,
  RINDEL_STONE,
  fitLayer,
  fitSolid,
  normalAbsorption,
  penetrationDepth,
  randomAbsorption,
  rayleighLayerImpedance,
  reflection,
} from '../src/physics/materials.ts';

const close = (a: number, b: number, tol: number, msg?: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b} ± ${tol}, got ${a}`);

test('matched impedance absorbs everything at normal incidence', () => {
  close(normalAbsorption(cx(Z0)), 1, 1e-12);
  close(reflection(cx(3 * Z0)).re, 0.5, 1e-12);
});

test('random-incidence absorption peaks near ζ ≈ 1.6 at 0.951', () => {
  // The classic maximum of the Paris integral for a real impedance.
  let best = 0;
  let at = 0;
  for (let z = 0.5; z < 4; z += 0.01) {
    const a = randomAbsorption(cx(z * Z0));
    if (a > best) [best, at] = [a, z];
  }
  close(best, 0.951, 0.002);
  close(at, 1.57, 0.05);
});

test('random-incidence absorption matches numerical integration for complex ζ', () => {
  const z = cx(2.5 * Z0, -1.7 * Z0);
  let sum = 0;
  const n = 20000;
  for (let k = 0; k < n; k++) {
    const th = ((k + 0.5) / n) * (Math.PI / 2);
    const r = reflection(z, th);
    sum += (1 - (r.re * r.re + r.im * r.im)) * Math.sin(2 * th) * (Math.PI / 2 / n);
  }
  close(randomAbsorption(z), sum, 1e-6);
});

test('stone fit is within 0.02 of Rindel’s table', () => {
  const fit = fitSolid(RINDEL_STONE);
  assert.ok(fit.error < 0.02, `rms ${fit.error}`);
  assert.equal(fit.material.kind, 'solid');
});

test('audience fit stays resolvable and follows the table', () => {
  const fit = fitLayer(RINDEL_AUDIENCE, AUDIENCE_HEIGHT);
  assert.equal(fit.material.kind, 'fluid');
  if (fit.material.kind !== 'fluid') return;
  const { resistivity, porosity } = fit.material;
  assert.ok(resistivity * porosity <= MAX_EFFECTIVE_RESISTIVITY * (1 + 1e-9));
  assert.ok(fit.error < 0.12, `rms ${fit.error}`);
  // Rising with frequency, like an audience.
  assert.ok(fit.fitted[1] < fit.fitted[5]);
  // At least three 2 cm cells of penetration at 1 kHz.
  assert.ok(penetrationDepth(resistivity, porosity, 1000) > 0.06);
  assert.equal(fit.fitted.length, OCTAVES.length);
});

test('a thin layer is nearly rigid, a lossless one has |R| = 1', () => {
  close(normalAbsorption(rayleighLayerImpedance(1e4, 0.5, 1e-4, 500)), 0, 0.01);
  close(normalAbsorption(rayleighLayerImpedance(0, 0.5, 0.3, 500)), 0, 1e-9);
});
