// The seat rows on their own, two ways.
//
// 1. Bloch cell: one row with sheared periodic sides and a Bloch phase φ per
//    period, f(r + D) = f(r)·e^{iφ}, D = (tread, riser). Sweeping φ gives the
//    dispersion of waves guided along the staircase, compared with the folded
//    sound line. A small dedicated complex-valued solver (rigid stone, PML on
//    top), cheap enough for the CPU.
// 2. Strip: a flight of rows under an oblique plane wave, on the GPU solver,
//    stepped against a smooth slope, with the grating frequencies marked.
import { AIR, C0, COURANT, RHO0, cellIndex, maxFrequency, pmlProfile, timeStep, type GridSpec, type SourceSpec } from './fdtd.ts';
import { gaussianPulse, sampleSignal, zeroMassPulse } from './analytic.ts';
import { fft, nextPow2 } from './spectra.ts';
import { theatreMaterials, EAR_HEIGHT, STONE_ID } from './theatre.ts';

// ------------------------------------------------------------------ geometry

export interface RowShape {
  riser: number; // m, whole cells
  tread: number;
}

export const period = (s: RowShape) => Math.hypot(s.riser, s.tread);
export const slopeAngle = (s: RowShape) => Math.atan2(s.riser, s.tread);

// Grating frequencies for a plane wave travelling up the slope at grazing angle
// θ to the mean surface (k∥ = k·cos θ) over rows of period d:
//   backward order opens (m = −1 radiates):  f = c / (d·(1 + cos θ))
//   Bragg reflection back along the path:     f = c / (2d·cos θ)
//   forward order m = +1 never radiates for θ ≥ 0, the −1 order onset is the one that matters.
// And the quarter-wave resonance of a riser-deep step, c/(4·riser).
export const gratingMarks = (s: RowShape, thetaDeg: number, c = C0) => {
  const d = period(s);
  const ct = Math.cos((thetaDeg * Math.PI) / 180);
  return {
    backwardOnset: c / (d * (1 + ct)),
    bragg: c / (2 * d * ct),
    quarterWave: c / (4 * s.riser),
  };
};

// ------------------------------------------------------------------ Bloch cell

export interface BlochOptions {
  shape: RowShape;
  dx: number;
  air: number; // m of air above the tread before the PML
  steps: number;
  fMax: number;
}

export const BLOCH_PML = 24;

// Spectrum of the field in one Bloch cell at phase φ, from a broadband kick:
// returns power per frequency bin, summed over a few probe points.
export const blochSpectrum = (o: BlochOptions, phi: number) => {
  const { dx } = o;
  const nx = Math.round(o.shape.tread / dx);
  const h = Math.round(o.shape.riser / dx);
  const ground = 4; // solid cells under the tread
  const ny = ground + Math.round(o.air / dx) + BLOCH_PML;
  const n = nx * ny;
  const dt = timeStep(dx, COURANT);
  const kappa = RHO0 * C0 * C0;
  const sy = pmlProfile(ny, 0, BLOCH_PML, dx);
  const solid = (j: number) => j < ground; // the tread; the riser comes from the sheared wrap
  // Complex fields as separate real and imaginary arrays.
  const field = () => ({ re: new Float64Array(n), im: new Float64Array(n) });
  const px = field();
  const py = field();
  const vx = field();
  const vy = field();
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  const p = (f: { re: Float64Array; im: Float64Array }, g: { re: Float64Array; im: Float64Array }, k: number) => ({
    re: f.re[k] + g.re[k],
    im: f.im[k] + g.im[k],
  });

  // Broadband start: a Gaussian blob of pressure off-centre, so every mode is excited.
  const pulse = gaussianPulse(o.fMax);
  const src = cellIndex({ nx }, Math.floor(nx / 3), ground + Math.round(0.3 / dx));
  const probes = [
    cellIndex({ nx }, Math.floor((2 * nx) / 3), ground + 2),
    cellIndex({ nx }, 1, ground + Math.round(0.15 / dx)),
    cellIndex({ nx }, Math.floor(nx / 2), ground + Math.round(0.5 / dx)),
  ];
  const rec = probes.map(() => ({ re: new Float64Array(o.steps), im: new Float64Array(o.steps) }));

  for (let step = 0; step < o.steps; step++) {
    // Velocities. Right neighbour of (nx − 1, j) is (0, j − h)·e^{iφ}.
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (solid(j)) {
          vx.re[k] = vx.im[k] = vy.re[k] = vy.im[k] = 0;
          continue;
        }
        // x face
        let rr: number;
        let ri: number;
        let rightSolid: boolean;
        if (i < nx - 1) {
          rightSolid = solid(j);
          const q = p(px, py, k + 1);
          rr = q.re;
          ri = q.im;
        } else {
          const jj = j - h;
          rightSolid = jj < 0 || solid(jj);
          if (rightSolid) {
            rr = ri = 0;
          } else {
            const q = p(px, py, jj * nx);
            rr = c * q.re - s * q.im;
            ri = s * q.re + c * q.im;
          }
        }
        const here = p(px, py, k);
        if (rightSolid) {
          vx.re[k] = vx.im[k] = 0;
        } else {
          vx.re[k] -= (dt / (RHO0 * dx)) * (rr - here.re);
          vx.im[k] -= (dt / (RHO0 * dx)) * (ri - here.im);
        }
        // y face, with the top PML
        if (j < ny - 1 && !solid(j + 1)) {
          const up = p(px, py, k + nx);
          const a = 0.5 * sy.face[j] * dt;
          vy.re[k] = ((1 - a) * vy.re[k] - (dt / (RHO0 * dx)) * (up.re - here.re)) / (1 + a);
          vy.im[k] = ((1 - a) * vy.im[k] - (dt / (RHO0 * dx)) * (up.im - here.im)) / (1 + a);
        } else {
          vy.re[k] = vy.im[k] = 0;
        }
      }
    }
    // Pressures. Left neighbour face of (0, j) is (nx − 1, j + h)·e^{−iφ}.
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (solid(j)) {
          px.re[k] = px.im[k] = py.re[k] = py.im[k] = 0;
          continue;
        }
        let lr = 0;
        let li = 0;
        if (i > 0) {
          lr = vx.re[k - 1];
          li = vx.im[k - 1];
        } else {
          const jj = j + h;
          if (jj < ny) {
            const kk = jj * nx + nx - 1;
            lr = c * vx.re[kk] + s * vx.im[kk];
            li = -s * vx.re[kk] + c * vx.im[kk];
          }
        }
        const br = j > 0 ? vy.re[k - nx] : 0;
        const bi = j > 0 ? vy.im[k - nx] : 0;
        const a = 0.5 * sy.centre[j] * dt;
        px.re[k] -= ((kappa * dt) / dx) * (vx.re[k] - lr);
        px.im[k] -= ((kappa * dt) / dx) * (vx.im[k] - li);
        py.re[k] = ((1 - a) * py.re[k] - ((kappa * dt) / dx) * (vy.re[k] - br)) / (1 + a);
        py.im[k] = ((1 - a) * py.im[k] - ((kappa * dt) / dx) * (vy.im[k] - bi)) / (1 + a);
      }
    }
    px.re[src] += pulse.value((step + 0.5) * dt);
    probes.forEach((k, q) => {
      rec[q].re[step] = px.re[k] + py.re[k];
      rec[q].im[step] = px.im[k] + py.im[k];
    });
  }

  // Power spectrum, skipping the source's own duration, with a Hann window.
  const start = Math.ceil(pulse.support[1] / dt);
  const len = o.steps - start;
  const size = nextPow2(2 * len);
  const power = new Float64Array(size / 2);
  for (const r of rec) {
    const re = new Float64Array(size);
    const im = new Float64Array(size);
    for (let k = 0; k < len; k++) {
      const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / len);
      re[k] = r.re[start + k] * w;
      im[k] = r.im[start + k] * w;
    }
    fft(re, im);
    for (let k = 0; k < size / 2; k++) power[k] += re[k] * re[k] + im[k] * im[k];
  }
  return { power, df: 1 / (dt * size) };
};

export interface BandPoint {
  k: number; // rad/m along the slope
  f: number; // Hz
  strength: number; // dB re the strongest peak at this k
}

// Local maxima of a spectrum, within `floor` dB of its strongest peak.
const peaks = (power: Float64Array, df: number, fMax: number, floor = 25) => {
  const kMax = Math.min(power.length - 2, Math.floor(fMax / df));
  let top = 0;
  for (let k = 2; k <= kMax; k++) top = Math.max(top, power[k]);
  const out: { f: number; strength: number }[] = [];
  for (let k = 2; k <= kMax; k++) {
    if (power[k] > power[k - 1] && power[k] >= power[k + 1]) {
      const strength = 10 * Math.log10(power[k] / top);
      if (strength > -floor) {
        // Parabolic interpolation of the peak position.
        const a = Math.log(power[k - 1]);
        const b = Math.log(power[k]);
        const cc = Math.log(power[k + 1]);
        const off = (0.5 * (a - cc)) / (a - 2 * b + cc);
        out.push({ f: (k + (Number.isFinite(off) ? off : 0)) * df, strength });
      }
    }
  }
  return out;
};

// Dispersion of the staircase: Bloch phase φ from 0 to π in `count` steps.
export const blochBands = (o: BlochOptions, count = 16, onProgress?: (done: number) => void): BandPoint[] => {
  const d = period(o.shape);
  const out: BandPoint[] = [];
  for (let q = 0; q < count; q++) {
    const phi = (Math.PI * (q + 0.5)) / count;
    const { power, df } = blochSpectrum(o, phi);
    for (const pk of peaks(power, df, o.fMax)) out.push({ k: phi / d, f: pk.f, strength: pk.strength });
    onProgress?.((q + 1) / count);
  }
  return out;
};

// The sound line folded into the first Brillouin zone: f = c·|k + 2πm/d|/2π.
// Below the lowest branch, waves are bound to the steps (evanescent above them).
export const foldedSoundLine = (d: number, fMax: number, c = C0, points = 60) => {
  const lines: { k: number[]; f: number[] }[] = [];
  for (let m = 0; m <= Math.ceil((2 * fMax * d) / c); m++) {
    for (const sign of m === 0 ? [1] : [1, -1]) {
      const k: number[] = [];
      const f: number[] = [];
      for (let p = 0; p <= points; p++) {
        const kk = (Math.PI / d) * (p / points);
        k.push(kk);
        f.push((c * Math.abs(kk + (sign * 2 * Math.PI * m) / d)) / (2 * Math.PI));
      }
      lines.push({ k, f });
    }
  }
  return lines;
};

// 2.5 cm puts Rindel's 0.75 × 0.35 m rows exactly on the grid (30 × 14 cells).
export const defaultBloch = (shape: RowShape): BlochOptions => ({ shape, dx: 0.025, air: 3, steps: 9000, fMax: 1000 });

// ------------------------------------------------------------------ strip

export interface StripOptions {
  shape: RowShape;
  dx: number;
  rows: number;
  theta: number; // grazing angle to the mean slope, degrees
  smooth: boolean;
}

export interface Strip {
  grid: GridSpec;
  source: SourceSpec;
  probes: number[]; // ear height above each tread centre
  steps: number;
  fs: number;
  fMax: number;
}

// Rows rising to the right from x = 0, preceded by a smooth lead-in that
// continues the mean slope downwards, under a plane wave launched over the
// lead-in. Smooth: the mean surface through the tread centres throughout.
export const buildStrip = (o: StripOptions): Strip => {
  const { dx } = o;
  const T = o.shape.tread;
  const H = o.shape.riser;
  const slope = H / T;
  const alpha = Math.atan(slope);
  const lead = 7;
  const pml = 32;
  const xMin = -lead * Math.cos(alpha) - 2 - pml * dx;
  const xMax = o.rows * T + 3 + pml * dx;
  const yMin = (xMin + T / 2) * slope - 0.2;
  const yMax = o.rows * H + EAR_HEIGHT + 5 + pml * dx;
  const nx = Math.ceil((xMax - xMin) / dx);
  const ny = Math.ceil((yMax - yMin) / dx);
  const mean = (x: number) => (x + T / 2) * slope;
  const stepped = (x: number) => (x < 0 ? Math.min(mean(x), 0) : Math.min(Math.floor(x / T) + 1, o.rows) * H);
  const height = (x: number) => (o.smooth || x < -T / 2 ? (x > o.rows * T - T / 2 ? o.rows * H : mean(x)) : stepped(x));
  const grid: GridSpec = {
    nx,
    ny,
    dx,
    pml: { left: pml, right: pml, bottom: 0, top: pml },
    materials: [AIR, theatreMaterials().stone],
    cells: new Uint8Array(nx * ny),
  };
  for (let i = 0; i < nx; i++) {
    const g = height(xMin + (i + 0.5) * dx);
    for (let j = 0; j < ny; j++) if (yMin + (j + 0.5) * dx < g) grid.cells[j * nx + i] = STONE_ID;
  }
  const at = (x: number, y: number) =>
    Math.min(Math.max(Math.floor((y - yMin) / dx), 0), ny - 1) * nx + Math.min(Math.max(Math.floor((x - xMin) / dx), 0), nx - 1);

  // Wavefront: a line perpendicular to the propagation direction, standing on
  // the lead-in. The ground mirrors its lower end, so only the upper end is
  // tapered (half a Hann window) to soften its edge wave.
  const dir = alpha + (o.theta * Math.PI) / 180;
  const ux = Math.cos(dir);
  const uy = Math.sin(dir);
  const foot = { x: -lead * Math.cos(alpha) + 1, y: mean(-lead * Math.cos(alpha) + 1) };
  const length = 9;
  const weights = new Float32Array(nx * ny);
  const samples = Math.ceil((2 * length) / dx);
  for (let s = 0; s <= samples; s++) {
    const t = (s / samples) * length; // along the wavefront, away from the ground
    const x = foot.x - uy * t;
    const y = foot.y + ux * t;
    const k = at(x, y);
    if (grid.cells[k] !== 0) continue;
    const w = Math.cos((Math.PI * s) / (2 * samples)) ** 2;
    weights[k] = Math.max(weights[k], w);
  }
  const dt = timeStep(dx);
  const fMax = maxFrequency(dx, 8);
  const steps = Math.ceil(((o.rows * period(o.shape) + lead + 4) / C0 + 0.06) / dt);
  const probes: number[] = [];
  for (let r = 1; r <= o.rows; r++) probes.push(at((r - 0.5) * T, r * H + EAR_HEIGHT));
  return { grid, source: { weights, signal: sampleSignal(zeroMassPulse(fMax), dt, steps) }, probes, steps, fs: 1 / dt, fMax };
};
