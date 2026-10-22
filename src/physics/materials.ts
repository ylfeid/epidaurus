// Surface materials: the impedance model the solver uses, the absorption it
// implies, and fits of the model to published octave-band absorption.
import { C0, RHO0, Z0, type Material } from './fdtd.ts';
import { abs, add, arg, cot, cx, div, mul, scale, sqrt, sub, type Complex } from './complex.ts';

export const OCTAVES = [63, 125, 250, 500, 1000, 2000, 4000, 8000] as const;

// Random-incidence absorption coefficients used for Epidaurus in
// J. H. Rindel, "Acoustical aspects of the development of Greek theaters in the
// 4th century B.C.E.", J. Acoust. Soc. Am. 157(3), 2042–2066 (2025), Table III.
export const RINDEL_STONE = [0.02, 0.02, 0.03, 0.03, 0.03, 0.04, 0.07, 0.07];
export const RINDEL_AUDIENCE = [0.16, 0.16, 0.24, 0.56, 0.69, 0.81, 0.78, 0.78];

// Height of the audience layer above each seat tread. A seated adult's head is
// roughly a metre above the seat; the layer is an equivalent fluid, not people.
export const AUDIENCE_HEIGHT = 0.9;

// ------------------------------------------------------------ impedance

// Z(jω) = R + jωM + K/(jω) of a locally reacting solid.
export const surfaceImpedance = (m: Material, f: number): Complex => {
  if (m.kind === 'rigid') return cx(Infinity);
  if (m.kind === 'fluid') return cx(Z0);
  const w = 2 * Math.PI * f;
  return cx(m.r, w * m.m - (w > 0 ? m.k / w : 0));
};

// Plane-wave reflection coefficient of a locally reacting surface at angle θ from the normal.
export const reflection = (z: Complex, theta = 0): Complex => {
  if (!Number.isFinite(z.re)) return cx(1);
  const zc = scale(z, Math.cos(theta));
  return div(sub(zc, cx(Z0)), add(zc, cx(Z0)));
};

export const normalAbsorption = (z: Complex) => {
  const r = abs(reflection(z));
  return 1 - r * r;
};

// Random-incidence (Paris) absorption of a locally reacting surface with
// normalized impedance ζ = |ζ|e^{jβ} = Z/ρc, integrated in closed form
// (e.g. Kuttruff, Room Acoustics, sec. 2.6):
//   α = (8 cos β/|ζ|)·[1 − (cos β/|ζ|)·ln(1 + 2|ζ|cos β + |ζ|²)
//                     + (cos 2β/(|ζ| sin β))·atan(|ζ| sin β/(1 + |ζ| cos β))]
export const randomAbsorption = (z: Complex) => {
  if (!Number.isFinite(z.re)) return 0;
  const zn = scale(z, 1 / Z0);
  const m = abs(zn);
  const b = arg(zn);
  const cb = Math.cos(b);
  const sb = Math.sin(b);
  const last =
    Math.abs(sb) < 1e-9
      ? 1 / (1 + m * cb) // the atan term's limit as β → 0
      : (Math.cos(2 * b) / (m * sb)) * Math.atan((m * sb) / (1 + m * cb));
  return ((8 * cb) / m) * (1 - (cb / m) * Math.log(1 + 2 * m * cb + m * m) + last);
};

// ------------------------------------------------------- audience layer

// Rayleigh model of a porous layer with flow resistivity σ and porosity φ:
// ρ_eff = (ρ/φ)·(1 + σφ/(jωρ)), K_eff = ρc²/φ, so
//   Zc = (ρc/φ)·√(1 − jσφ/(ωρ)),   k = (ω/c)·√(1 − jσφ/(ωρ)).
export const rayleighFluid = (sigma: number, porosity: number, f: number) => {
  const w = 2 * Math.PI * f;
  const ratio = sqrt(cx(1, (-sigma * porosity) / (w * RHO0)));
  return { z: scale(ratio, Z0 / porosity), k: scale(ratio, w / C0) };
};

// Surface impedance of a rigid-backed layer of thickness d: Zs = −j·Zc·cot(k d).
export const rayleighLayerImpedance = (sigma: number, porosity: number, d: number, f: number) => {
  const { z, k } = rayleighFluid(sigma, porosity, f);
  return mul(cx(0, -1), mul(z, cot(scale(k, d))));
};

// Penetration depth 1/Im(k) of the layer at frequency f.
export const penetrationDepth = (sigma: number, porosity: number, f: number) =>
  -1 / rayleighFluid(sigma, porosity, f).k.im;

// ------------------------------------------------------------------ fits

// Nelder–Mead minimisation, enough for two- and three-parameter fits.
export const minimize = (fn: (x: number[]) => number, start: number[], step = 0.5, iterations = 400) => {
  const n = start.length;
  let simplex = [start, ...start.map((_, i) => start.map((v, j) => (i === j ? v + step : v)))];
  let values = simplex.map(fn);
  for (let it = 0; it < iterations; it++) {
    const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
    simplex = order.map((i) => simplex[i]);
    values = order.map((i) => values[i]);
    const centroid = start.map((_, j) => simplex.slice(0, n).reduce((s, p) => s + p[j], 0) / n);
    const along = (t: number) => centroid.map((c, j) => c + t * (simplex[n][j] - c));
    const reflected = along(-1);
    const fr = fn(reflected);
    if (fr < values[0]) {
      const expanded = along(-2);
      const fe = fn(expanded);
      [simplex[n], values[n]] = fe < fr ? [expanded, fe] : [reflected, fr];
    } else if (fr < values[n - 1]) {
      [simplex[n], values[n]] = [reflected, fr];
    } else {
      const contracted = along(0.5);
      const fc = fn(contracted);
      if (fc < values[n]) {
        [simplex[n], values[n]] = [contracted, fc];
      } else {
        for (let i = 1; i <= n; i++) {
          simplex[i] = simplex[i].map((v, j) => simplex[0][j] + 0.5 * (v - simplex[0][j]));
          values[i] = fn(simplex[i]);
        }
      }
    }
  }
  const best = values.indexOf(Math.min(...values));
  return { x: simplex[best], value: values[best] };
};

const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length);

// Fit Z = R + K/(jω) to random-incidence absorption in the given octave bands.
// Parameters are searched in log space so they stay positive.
export const fitSolid = (target: number[], bands: readonly number[] = OCTAVES) => {
  const model = (p: number[]): Material => ({ kind: 'solid', r: Math.exp(p[0]), m: 0, k: Math.exp(p[1]) });
  const predict = (p: number[]) => bands.map((f) => randomAbsorption(surfaceImpedance(model(p), f)));
  const { x } = minimize((p) => rms(predict(p), target), [Math.log(100 * Z0), Math.log(1e7)], 1);
  const refined = minimize((p) => rms(predict(p), target), x, 0.1);
  return { material: model(refined.x), fitted: predict(refined.x), error: rms(predict(refined.x), target) };
};

// The drag the solver sees is σφ. Above about 10 kPa·s/m² the wave dies within
// a couple of centimetres and the layer is no longer resolved on a 2 cm grid, so
// the fit is held to σφ ≤ this.
export const MAX_EFFECTIVE_RESISTIVITY = 1e4;

// Fit flow resistivity and porosity of a rigid-backed layer of height d.
export const fitLayer = (target: number[], d: number, bands: readonly number[] = OCTAVES) => {
  const params = (p: number[]) => {
    const porosity = 1 / (1 + Math.exp(-p[1]));
    const resistivity = Math.min(Math.exp(p[0]), MAX_EFFECTIVE_RESISTIVITY / porosity);
    return { resistivity, porosity };
  };
  const predict = (p: number[]) => {
    const { resistivity, porosity } = params(p);
    return bands.map((f) => randomAbsorption(rayleighLayerImpedance(resistivity, porosity, d, f)));
  };
  const cost = (p: number[]) => rms(predict(p), target);
  let best = { x: [0, 0], value: Infinity };
  for (const a of [8, 10, 12]) {
    for (const b of [-2, 0, 2]) {
      const r = minimize(cost, [a, b], 1);
      if (r.value < best.value) best = r;
    }
  }
  const refined = minimize(cost, best.x, 0.1);
  const material: Material = { kind: 'fluid', ...params(refined.x) };
  return { material, fitted: predict(refined.x), error: cost(refined.x) };
};
