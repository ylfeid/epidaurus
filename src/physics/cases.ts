// Validation cases: FDTD runs with a closed-form answer. Each case builds its
// grids, runs them through a Runner (the CPU reference in tests/, the GPU on
// the validation page) and reports error metrics plus curves to plot.
import {
  AIR,
  C0,
  CpuFdtd,
  RIGID,
  cellIndex,
  emptyGrid,
  numericalWavenumber,
  maxFrequency,
  timeStep,
  type GridSpec,
  type Material,
  type SourceSpec,
} from './fdtd.ts';
import { gaussianPulse, lineSourcePressure, pointSourcePressure, sampleSignal, woodFrequency } from './analytic.ts';
import {
  AUDIENCE_HEIGHT,
  RINDEL_AUDIENCE,
  fitLayer,
  reflection,
  rayleighLayerImpedance,
  surfaceImpedance,
} from './materials.ts';
import { abs, cx, div, exp, mul, sub, type Complex } from './complex.ts';
import { convolve, db, impulseResponse, lineToPoint, nextPow2, relativeError, spectrum, taper } from './spectra.ts';

export interface Runner {
  run(grid: GridSpec, source: SourceSpec, probes: number[], steps: number): Promise<Float32Array>;
}

export const cpuRunner: Runner = {
  async run(grid, source, probes, steps) {
    const sim = new CpuFdtd(grid);
    sim.setSource(source);
    return sim.run(steps, probes);
  },
};

export interface Metric {
  label: string;
  value: number;
  unit: string;
  limit: number; // pass when value ≤ limit
}

export interface Curve {
  label: string;
  color: string;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  dashed?: boolean;
}

export interface Plot {
  title: string;
  xLabel: string;
  curves: Curve[];
  yRange?: [number, number];
}

export interface CaseResult {
  metrics: Metric[];
  plots: Plot[];
  cells: number;
  steps: number;
}

export interface Case {
  id: string;
  title: string;
  description: string;
  run(runner: Runner, dx: number): Promise<CaseResult>;
}

// Probe series q from an interleaved recording.
const column = (rec: Float32Array, probes: number, q: number) => {
  const out = new Float64Array(rec.length / probes);
  for (let n = 0; n < out.length; n++) out[n] = rec[n * probes + q];
  return out;
};

const pointSource = (grid: GridSpec, k: number, signal: Float32Array): SourceSpec => {
  const weights = new Float32Array(grid.nx * grid.ny);
  weights[k] = 1;
  return { weights, signal };
};

const times = (steps: number, dt: number) => Float64Array.from({ length: steps }, (_, n) => (n + 1) * dt * 1000);

const peak = (x: ArrayLike<number>) => {
  let m = 0;
  for (let k = 0; k < x.length; k++) m = Math.max(m, Math.abs(x[k]));
  return m;
};

// ---------------------------------------------------------------- free field

const freeField: Case = {
  id: 'free-field',
  title: 'free-field line source',
  description:
    'a Gaussian pulse from one cell in an open domain, against the exact 2D Green’s function convolved with the same pulse. ' +
    'probes sit along the grid axis and the diagonal, where numerical dispersion differs. also checks the 1/√r decay of the peak ' +
    'and, after the 2D → 3D correction, the 1/r point-source waveform.',
  async run(runner, dx) {
    const ppw = 8;
    const fMax = maxFrequency(dx, ppw);
    const pulse = gaussianPulse(fMax);
    const pml = 24;
    const radii = [30, 60, 120]; // cells
    const half = radii[radii.length - 1] + 20 + pml;
    const grid = emptyGrid(2 * half, 2 * half, dx, pml);
    const dt = timeStep(dx);
    const centre = cellIndex(grid, half, half);
    const rMax = radii[radii.length - 1] * dx;
    const steps = Math.ceil((rMax / C0 + pulse.support[1] + 0.6 * rMax / C0) / dt);
    const probes = [
      ...radii.map((r) => cellIndex(grid, half + r, half)),
      ...radii.map((r) => cellIndex(grid, half + Math.round(r / Math.SQRT2), half + Math.round(r / Math.SQRT2))),
    ];
    const signal = sampleSignal(pulse.value, dt, steps);
    const rec = await runner.run(grid, pointSource(grid, centre, signal), probes, steps);

    const t = times(steps, dt);
    const metrics: Metric[] = [];
    const curves: Curve[] = [];
    const colors = ['--series-1', '--series-2', '--series-4'];
    const peaks: number[] = [];
    probes.forEach((_, q) => {
      const axis = q < radii.length;
      const ri = radii[q % radii.length];
      const di = axis ? ri : Math.round(ri / Math.SQRT2) * Math.SQRT2;
      const r = di * dx;
      const fdtd = column(rec, probes.length, q);
      const exact = Float64Array.from({ length: steps }, (_, n) =>
        lineSourcePressure(pulse.derivative, pulse.support, r, (n + 1) * dt, dx, dt),
      );
      metrics.push({
        label: `waveform error, r = ${r.toFixed(2)} m ${axis ? 'axis' : 'diagonal'}`,
        value: 100 * relativeError(fdtd, exact),
        unit: '%',
        limit: 10,
      });
      if (axis) {
        peaks.push(peak(fdtd));
        curves.push({ label: `${ri}Δx`, color: colors[q], x: t, y: fdtd });
        curves.push({ label: 'exact', color: '--series-3', x: t, y: exact, dashed: true });
      }
    });
    // Peak ratio between the outer and inner axis probes against √(r₁/r₂).
    const decay = peaks[peaks.length - 1] / peaks[0];
    const expected = Math.sqrt(radii[0] / radii[radii.length - 1]);
    metrics.push({ label: 'peak decay vs √(r₁/r₂)', value: 100 * Math.abs(decay / expected - 1), unit: '%', limit: 5 });

    // 2D → 3D: the corrected far probe should match the 1/r point-source pulse.
    const far = column(rec, probes.length, radii.length - 1);
    const rFar = radii[radii.length - 1] * dx;
    // Correct the impulse response (sample k at lag (k + ½)Δt), then convolve the pulse back in.
    const h2 = impulseResponse(far, signal, 1 / dt, fMax * 1.5);
    const corrected = convolve(lineToPoint(h2, 1 / dt, C0, dt / 2), signal);
    const point = Float64Array.from({ length: steps }, (_, n) =>
      pointSourcePressure(pulse.derivative, rFar, (n + 1) * dt, dx, dt),
    );
    metrics.push({ label: '2D → 3D corrected waveform error', value: 100 * relativeError(corrected, point), unit: '%', limit: 10 });

    return {
      metrics,
      cells: grid.nx * grid.ny,
      steps,
      plots: [
        { title: 'pressure at the axis probes', xLabel: 't (ms)', curves },
        {
          title: '2D → 3D correction at the far probe',
          xLabel: 't (ms)',
          curves: [
            { label: 'corrected FDTD', color: '--series-1', x: t, y: corrected },
            { label: '3D point source', color: '--series-3', x: t, y: point, dashed: true },
          ],
        },
      ],
    };
  },
};

// --------------------------------------------------------------- rigid wall

const rigidWall: Case = {
  id: 'rigid-wall',
  title: 'rigid-wall reflection',
  description:
    'the same pulse above a rigid floor (the bottom edge of the grid, with no PML). the exact answer is the direct wave plus ' +
    'an image source mirrored in the floor.',
  async run(runner, dx) {
    const fMax = maxFrequency(dx, 8);
    const pulse = gaussianPulse(fMax);
    const pml = 24;
    const nx = 260 + 2 * pml;
    const ny = 140 + pml;
    const grid = emptyGrid(nx, ny, dx, { left: pml, right: pml, bottom: 0, top: pml });
    const dt = timeStep(dx);
    const si = pml + 40;
    const sj = 20;
    const src = cellIndex(grid, si, sj);
    const offsets: [number, number][] = [
      [60, 5],
      [120, 30],
      [200, 2],
    ];
    const probes = offsets.map(([di, j]) => cellIndex(grid, si + di, j));
    const rMax = Math.hypot(200, 2 * sj) * dx;
    const steps = Math.ceil((rMax / C0 + pulse.support[1] + 0.3 * rMax / C0) / dt);
    const signal = sampleSignal(pulse.value, dt, steps);
    const rec = await runner.run(grid, pointSource(grid, src, signal), probes, steps);

    const t = times(steps, dt);
    const metrics: Metric[] = [];
    const curves: Curve[] = [];
    offsets.forEach(([di, j], q) => {
      const x = di * dx;
      const yDirect = (j - sj) * dx;
      const yImage = (j + sj + 1) * dx; // image of the source centre in the floor at y = 0
      const fdtd = column(rec, probes.length, q);
      const exact = Float64Array.from({ length: steps }, (_, n) => {
        const tn = (n + 1) * dt;
        return (
          lineSourcePressure(pulse.derivative, pulse.support, Math.hypot(x, yDirect), tn, dx, dt) +
          lineSourcePressure(pulse.derivative, pulse.support, Math.hypot(x, yImage), tn, dx, dt)
        );
      });
      metrics.push({
        label: `waveform error, ${(x).toFixed(2)} m out, ${((j + 0.5) * dx).toFixed(2)} m up`,
        value: 100 * relativeError(fdtd, exact),
        unit: '%',
        limit: 10,
      });
      if (q === 1) {
        curves.push({ label: 'FDTD', color: '--series-1', x: t, y: fdtd });
        curves.push({ label: 'direct + image', color: '--series-3', x: t, y: exact, dashed: true });
      }
    });
    return {
      metrics,
      cells: nx * ny,
      steps,
      plots: [{ title: 'direct sound and floor reflection (middle probe)', xLabel: 't (ms)', curves }],
    };
  },
};

// ------------------------------------------------------------ plane waves in a duct

// A plane-wave tube: a duct a few cells high with rigid sides, PML at the far
// end and the sample at x = 0. Returns R(f) from a run with the sample and a
// reference run where the sample is replaced by PML.
const tube = async (runner: Runner, dx: number, build: (grid: GridSpec, wall: number) => void, wall: number) => {
  const fMax = maxFrequency(dx, 8);
  const pulse = gaussianPulse(fMax);
  const pml = 40;
  const nx = wall + 400 + pml;
  const ny = 4;
  const dt = timeStep(dx);
  const sourceAt = wall + 300;
  const probeAt = wall + 40;
  const lineSource = (grid: GridSpec, steps: number): SourceSpec => {
    const weights = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) weights[cellIndex(grid, sourceAt, j)] = 1;
    return { weights, signal: sampleSignal(pulse.value, dt, steps) };
  };
  // Long enough for the reflection to pass the probe and ring down.
  const steps = nextPow2(Math.ceil(((2 * (sourceAt - wall) * dx) / C0 + 8 * pulse.support[1]) / dt));
  const sample = emptyGrid(nx, ny, dx, { left: 0, right: pml, bottom: 0, top: 0 });
  build(sample, wall);
  const reference = emptyGrid(nx, ny, dx, { left: pml, right: pml, bottom: 0, top: 0 });
  const probe = [cellIndex(sample, probeAt, 1)];
  const withSample = await runner.run(sample, lineSource(sample, steps), probe, steps);
  const incident = await runner.run(reference, lineSource(reference, steps), probe, steps);
  const reflected = Float64Array.from(withSample, (v, n) => v - incident[n]);
  const size = 4 * steps;
  const si = spectrum(taper(Float64Array.from(incident)), 1 / dt, size);
  const sr = spectrum(taper(reflected), 1 / dt, size);
  // The reflection travels 2D further than the incident wave, D = probe − wall face.
  const distance = (probeAt + 0.5 - wall) * dx;
  const f: number[] = [];
  const r: Complex[] = [];
  for (let k = 1; k * si.df <= fMax; k++) {
    const freq = k * si.df;
    const w = 2 * Math.PI * freq;
    const ratio = div(cx(sr.re[k], sr.im[k]), cx(si.re[k], si.im[k]));
    f.push(freq);
    // Use the scheme's own wavenumber so its dispersion over 2D doesn't show up as boundary error.
    r.push(mul(ratio, exp(cx(0, numericalWavenumber(w, dx, dt) * 2 * distance))));
  }
  return { f, r, fMax, cells: 2 * nx * ny, steps: 2 * steps };
};

const reflectionError = (f: number[], r: Complex[], exact: (f: number) => Complex, fLow: number, fHigh: number) => {
  let worstMag = 0;
  let worst = 0;
  f.forEach((freq, k) => {
    if (freq < fLow || freq > fHigh) return;
    const e = exact(freq);
    worstMag = Math.max(worstMag, Math.abs(abs(r[k]) - abs(e)));
    worst = Math.max(worst, abs(sub(r[k], e)));
  });
  return { worstMag, worst };
};

const impedanceWall: Case = {
  id: 'impedance',
  title: 'impedance boundary, normal incidence',
  description:
    'a plane wave in a rigid duct hits a locally reacting wall Z = R + jωM + K/(jω). the reflection coefficient from the ' +
    'run (sample run minus a reference run) is compared with (Z − ρc)/(Z + ρc).',
  async run(runner, dx) {
    const z0 = 1.204 * C0;
    const tests: { label: string; mat: Material; color: string }[] = [
      { label: 'matched R = ρc', mat: { kind: 'solid', r: z0, m: 0, k: 0 }, color: '--series-1' },
      { label: 'R = 4ρc, K = 2·10⁵ Pa/m', mat: { kind: 'solid', r: 4 * z0, m: 0, k: 2e5 }, color: '--series-2' },
      { label: 'R = ρc/2, M = 0.5 kg/m²', mat: { kind: 'solid', r: z0 / 2, m: 0.5, k: 0 }, color: '--series-4' },
    ];
    const metrics: Metric[] = [];
    const curves: Curve[] = [];
    let cells = 0;
    let steps = 0;
    for (const test of tests) {
      const wall = 10;
      const res = await tube(
        runner,
        dx,
        (grid, w) => {
          grid.materials = [AIR, test.mat];
          for (let j = 0; j < grid.ny; j++) for (let i = 0; i < w; i++) grid.cells[cellIndex(grid, i, j)] = 1;
        },
        wall,
      );
      cells = res.cells;
      steps += res.steps;
      const exact = (f: number) => reflection(surfaceImpedance(test.mat, f));
      const err = reflectionError(res.f, res.r, exact, 50, res.fMax / 2);
      metrics.push({ label: `|R − R_exact| max, ${test.label}`, value: err.worst, unit: '', limit: 0.03 });
      curves.push({ label: test.label, color: test.color, x: res.f, y: res.r.map(abs) });
      curves.push({ label: '', color: '--series-3', x: res.f, y: res.f.map((f) => abs(exact(f))), dashed: true });
    }
    return {
      metrics,
      cells,
      steps,
      plots: [{ title: '|R(f)|: FDTD (solid) vs exact (dashed)', xLabel: 'f (Hz)', curves, yRange: [0, 1] }],
    };
  },
};

const porousLayer: Case = {
  id: 'porous-layer',
  title: 'porous (audience) layer',
  description:
    'a rigid-backed layer of Rayleigh fluid with flow resistivity σ and porosity φ, the model used for the audience. ' +
    'compared with the transfer-matrix result Zs = −j·Zc·cot(k d). the second layer is the audience fit.',
  async run(runner, dx) {
    const audience = fitLayer(RINDEL_AUDIENCE, AUDIENCE_HEIGHT).material as Extract<Material, { kind: 'fluid' }>;
    const tests = [
      { sigma: 5000, phi: 0.9, d: 0.5, color: '--series-1' },
      { sigma: audience.resistivity, phi: audience.porosity, d: AUDIENCE_HEIGHT, color: '--series-2' },
    ];
    const metrics: Metric[] = [];
    const curves: Curve[] = [];
    let cells = 0;
    let steps = 0;
    for (const test of tests) {
      const layer = Math.round(test.d / dx);
      const res = await tube(
        runner,
        dx,
        (grid, w) => {
          grid.materials = [AIR, { kind: 'fluid', resistivity: test.sigma, porosity: test.phi }, RIGID];
          for (let j = 0; j < grid.ny; j++) {
            for (let i = 0; i < w; i++) grid.cells[cellIndex(grid, i, j)] = i < w - layer ? 2 : 1;
          }
        },
        layer + 4,
      );
      cells = res.cells;
      steps += res.steps;
      const exact = (f: number) => reflection(rayleighLayerImpedance(test.sigma, test.phi, layer * dx, f));
      const err = reflectionError(res.f, res.r, exact, 50, res.fMax / 2);
      const label = `σ = ${(test.sigma / 1000).toFixed(1)} kPa·s/m², φ = ${test.phi.toFixed(2)}, d = ${(layer * dx).toFixed(2)} m`;
      metrics.push({ label: `|R − R_exact| max, ${label}`, value: err.worst, unit: '', limit: 0.05 });
      curves.push({ label, color: test.color, x: res.f, y: res.r.map((r) => 1 - abs(r) ** 2) });
      curves.push({ label: '', color: '--series-3', x: res.f, y: res.f.map((f) => 1 - abs(exact(f)) ** 2), dashed: true });
    }
    return {
      metrics,
      cells,
      steps,
      plots: [{ title: 'normal-incidence absorption 1 − |R|²', xLabel: 'f (Hz)', curves, yRange: [0, 1] }],
    };
  },
};

// ------------------------------------------------------------------ grating

const grating: Case = {
  id: 'grating',
  title: 'periodic grating',
  description:
    'a plane wave falls on a rigid rectangular-groove grating with the period of one seat row (0.75 m), simulated as a single ' +
    'period with periodic sides. the reflected field is split into Floquet orders along a line above the grating. below the ' +
    'Rayleigh–Wood frequency c/d only the specular order can carry energy; above it the ±1 orders open at the angle the ' +
    'grating equation predicts, and the energy of all propagating orders must add up to the incident energy.',
  async run(runner, dx) {
    const fMax = maxFrequency(dx, 8);
    const pulse = gaussianPulse(fMax);
    const period = Math.round(0.75 / dx);
    const d = period * dx;
    const depth = Math.round(0.38 / dx);
    const base = 4;
    const pml = 40;
    const lineAt = base + depth + Math.round(1.5 / dx);
    const sourceAt = lineAt + Math.round(1.5 / dx);
    const ny = sourceAt + Math.round(1 / dx) + pml;
    const dt = timeStep(dx);
    const build = (withGrating: boolean) => {
      const grid = emptyGrid(period, ny, dx, { left: 0, right: 0, bottom: withGrating ? 0 : pml, top: pml });
      grid.periodic = { shift: 0 };
      grid.materials = [AIR, RIGID];
      if (withGrating) {
        for (let j = 0; j < base + depth; j++) {
          for (let i = 0; i < period; i++) {
            const groove = j >= base && i < period / 2;
            if (!groove) grid.cells[cellIndex(grid, i, j)] = 1;
          }
        }
      }
      return grid;
    };
    // Grooves ring at their resonances, so record for a long time.
    const steps = nextPow2(Math.ceil((60 * d) / C0 / dt));
    const probes = Array.from({ length: period }, (_, i) => cellIndex({ nx: period }, i, lineAt));
    const source = (grid: GridSpec): SourceSpec => {
      const weights = new Float32Array(period * ny);
      for (let i = 0; i < period; i++) weights[cellIndex(grid, i, sourceAt)] = 1;
      return { weights, signal: sampleSignal(pulse.value, dt, steps) };
    };
    const g = build(true);
    const r = build(false);
    const recG = await runner.run(g, source(g), probes, steps);
    const recR = await runner.run(r, source(r), probes, steps);

    // Incident spectrum at the line, and reflected spectra per probe.
    const size = 2 * steps;
    const inc = spectrum(taper(column(recR, period, 0)), 1 / dt, size);
    const refl = probes.map((_, q) => {
      const a = column(recG, period, q);
      const b = column(recR, period, q);
      return spectrum(taper(Float64Array.from(a, (v, n) => v - b[n]), 0.05), 1 / dt, size);
    });

    const fWood = woodFrequency(d);
    const fTop = Math.min(fMax / 2, 2.6 * fWood);
    const freqs: number[] = [];
    const e0: number[] = [];
    const e1: number[] = [];
    const total: number[] = [];
    let worst = 0;
    let worstBelow = 0;
    const kStep = Math.max(1, Math.round(4 / inc.df));
    for (let k = kStep; k * inc.df <= fTop; k += kStep) {
      const f = k * inc.df;
      const iPow = inc.re[k] ** 2 + inc.im[k] ** 2;
      let sum = 0;
      const orders: number[] = [];
      for (let m = 0; m <= Math.floor((f * d) / C0); m++) {
        // Order ±m together: Σ_i x_i·e^{−j2πmi/N}, both signs, normalized by N.
        let pm = 0;
        for (const s of m === 0 ? [0] : [m, -m]) {
          let re = 0;
          let im = 0;
          for (let i = 0; i < period; i++) {
            const ph = (-2 * Math.PI * s * (i + 0.5)) / period;
            const xr = refl[i].re[k];
            const xi = refl[i].im[k];
            re += xr * Math.cos(ph) - xi * Math.sin(ph);
            im += xr * Math.sin(ph) + xi * Math.cos(ph);
          }
          pm += (re * re + im * im) / (period * period);
        }
        const cos = Math.sqrt(1 - ((m * C0) / (f * d)) ** 2);
        orders.push((pm * cos) / iPow);
        sum += (pm * cos) / iPow;
      }
      freqs.push(f);
      e0.push(orders[0]);
      e1.push(orders[1] ?? 0);
      total.push(sum);
      // Evanescent orders just below their cut-off still reach the line, so skip ±6% around each.
      const nearCutoff = [1, 2].some((m) => Math.abs(f / (m * fWood) - 1) < 0.06);
      if (!nearCutoff && f > 60) {
        worst = Math.max(worst, Math.abs(sum - 1));
        if (f < fWood) worstBelow = Math.max(worstBelow, Math.abs(orders[0] - 1));
      }
    }
    // Where the first order opens: the lowest frequency carrying more than 1% in m = ±1.
    const onset = freqs.find((_, k) => e1[k] > 0.01) ?? NaN;

    return {
      cells: 2 * period * ny,
      steps: 2 * steps,
      metrics: [
        { label: 'energy balance |Σ E_m − 1| max', value: worst, unit: '', limit: 0.03 },
        { label: '|E₀ − 1| below c/d', value: worstBelow, unit: '', limit: 0.03 },
        { label: `first-order onset vs c/d = ${fWood.toFixed(0)} Hz`, value: 100 * Math.abs(onset / fWood - 1), unit: '%', limit: 3 },
      ],
      plots: [
        {
          title: `reflected energy per order (c/d = ${fWood.toFixed(0)} Hz)`,
          xLabel: 'f (Hz)',
          yRange: [0, 1.1],
          curves: [
            { label: 'E₀ specular', color: '--series-1', x: freqs, y: e0 },
            { label: 'E±1', color: '--series-2', x: freqs, y: e1 },
            { label: 'Σ', color: '--series-3', x: freqs, y: total, dashed: true },
          ],
        },
      ],
    };
  },
};

// ---------------------------------------------------------------- PML

const pmlReflection: Case = {
  id: 'pml',
  title: 'PML reflection',
  description:
    'a pulse next to the absorbing boundary in a small domain, against the same probe in a domain large enough that nothing ' +
    'returns in the window. the difference is what the PML reflects.',
  async run(runner, dx) {
    const fMax = maxFrequency(dx, 8);
    const pulse = gaussianPulse(fMax);
    const pml = 24;
    const small = 120;
    const big = small + 300;
    const dt = timeStep(dx);
    const steps = Math.ceil((2 * (small * dx)) / C0 / dt);
    const run = async (n: number) => {
      const grid = emptyGrid(n, n, dx, pml);
      const c = Math.floor(n / 2);
      const k = cellIndex(grid, c, c);
      const probe = [cellIndex(grid, c + 30, c + 10)];
      return runner.run(grid, pointSource(grid, k, sampleSignal(pulse.value, dt, steps)), probe, steps);
    };
    const a = await run(small);
    const b = await run(big);
    const diff = Float64Array.from(a, (v, n) => v - b[n]);
    const t = times(steps, dt);
    return {
      cells: small * small + big * big,
      steps: 2 * steps,
      metrics: [{ label: 'reflected / direct peak', value: db(peak(diff) / peak(b)), unit: 'dB', limit: -40 }],
      plots: [
        {
          title: 'probe near the PML: small domain minus large domain',
          xLabel: 't (ms)',
          curves: [
            { label: 'direct (large domain)', color: '--series-3', x: t, y: b },
            { label: 'difference ×100', color: '--series-2', x: t, y: diff.map((v) => 100 * v) },
          ],
        },
      ],
    };
  },
};

export const CASES: Case[] = [freeField, rigidWall, impedanceWall, porousLayer, grating, pmlReflection];

// ---------------------------------------------------------- shader vs CPU

// A small scene with every branch of the update in it (PML, rigid and
// impedance solids, a porous patch, a rigid outer wall, the sheared periodic
// wrap), run by two runners. Used to check the shaders against CpuFdtd.
export const crossCheck = async (a: Runner, b: Runner): Promise<CaseResult> => {
  const dx = 0.05;
  const dt = timeStep(dx);
  const steps = 600;
  const pulse = gaussianPulse(maxFrequency(dx, 8));
  const signal = sampleSignal(pulse.value, dt, steps);
  const scenes: { name: string; grid: GridSpec; src: number; probes: number[] }[] = [];

  const open = emptyGrid(90, 70, dx, { left: 16, right: 16, bottom: 0, top: 16 });
  open.materials = [AIR, RIGID, { kind: 'solid', r: 900, m: 0.2, k: 3e6 }, { kind: 'fluid', resistivity: 8000, porosity: 0.5 }];
  for (let j = 0; j < 70; j++) {
    for (let i = 0; i < 90; i++) {
      const k = cellIndex(open, i, j);
      if (j < 3) open.cells[k] = 2;
      else if (i > 55 && i < 62 && j < 30) open.cells[k] = 1;
      else if (i > 20 && i < 40 && j >= 3 && j < 12) open.cells[k] = 3;
      else if (i >= 30 && i < 36 && j > 40 && j < 46) open.cells[k] = 2;
    }
  }
  scenes.push({
    name: 'open scene',
    grid: open,
    src: cellIndex(open, 45, 25),
    probes: [cellIndex(open, 30, 8), cellIndex(open, 70, 10), cellIndex(open, 33, 47), cellIndex(open, 80, 60)],
  });

  const stairs = emptyGrid(15, 90, dx, { left: 0, right: 0, bottom: 0, top: 16 });
  stairs.periodic = { shift: 7 };
  stairs.materials = [AIR, { kind: 'solid', r: 5e4, m: 0, k: 6e7 }];
  for (let j = 0; j < 30; j++) for (let i = 0; i < 15; i++) if (j < 20 + Math.floor((7 * i) / 15)) stairs.cells[cellIndex(stairs, i, j)] = 1;
  scenes.push({
    name: 'periodic stairs',
    grid: stairs,
    src: cellIndex(stairs, 7, 50),
    probes: [cellIndex(stairs, 0, 30), cellIndex(stairs, 14, 40), cellIndex(stairs, 5, 70)],
  });

  const metrics: Metric[] = [];
  const curves: Curve[] = [];
  let cells = 0;
  for (const scene of scenes) {
    const source = pointSource(scene.grid, scene.src, signal);
    const ra = await a.run(scene.grid, source, scene.probes, steps);
    const rb = await b.run(scene.grid, source, scene.probes, steps);
    let diff = 0;
    for (let k = 0; k < ra.length; k++) diff = Math.max(diff, Math.abs(ra[k] - rb[k]));
    metrics.push({ label: `max |GPU − CPU| / max |p|, ${scene.name}`, value: diff / peak(rb), unit: '', limit: 1e-3 });
    cells += scene.grid.nx * scene.grid.ny;
    if (curves.length === 0) {
      const t = times(steps, dt);
      curves.push({ label: 'GPU', color: '--series-1', x: t, y: column(ra, scene.probes.length, 1) });
      curves.push({ label: 'CPU reference', color: '--series-2', x: t, y: column(rb, scene.probes.length, 1), dashed: true });
    }
  }
  return { metrics, cells, steps: 2 * steps * scenes.length, plots: [{ title: 'probe behind the rigid block', xLabel: 't (ms)', curves }] };
};
