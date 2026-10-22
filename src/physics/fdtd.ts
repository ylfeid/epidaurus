// 2D linear acoustics on a staggered pressure–velocity grid, plus a CPU
// reference solver. CpuFdtd mirrors src/shaders/fdtd.wgsl branch for branch,
// so the tests in tests/ exercise the same update the GPU runs.
//
// Layout, with cell k = j·nx + i and j pointing up:
//   p  = px + py at the cell centre ((i + ½)Δx, (j + ½)Δx), split for the PML
//   vx at the face between cells (i, j) and (i + 1, j)
//   vy at the face between cells (i, j) and (i, j + 1)
// One step takes v from n − ½ to n + ½ using pⁿ, then p from n to n + 1.

export const C0 = 343; // speed of sound, m/s (air at about 20 °C)
export const RHO0 = 1.204; // density of air, kg/m³
export const Z0 = RHO0 * C0; // characteristic impedance, Pa·s/m

// c·Δt/Δx. The 2D stability limit is 1/√2 ≈ 0.707; 0.6 leaves margin and keeps
// the dispersion error below that of the 1/√2 limit along the axes' diagonals.
export const COURANT = 0.6;

export const timeStep = (dx: number, courant = COURANT) => (courant * dx) / C0;

// Grid spacing that resolves fMax with `ppw` points per wavelength.
export const spacingFor = (fMax: number, ppw = 8) => C0 / (fMax * ppw);
export const maxFrequency = (dx: number, ppw = 8) => C0 / (dx * ppw);

// Numerical dispersion along a grid axis: the scheme propagates a plane wave
// of angular frequency ω with the wavenumber k̃ that solves
//   sin(ωΔt/2)/(cΔt) = sin(k̃Δx/2)/Δx,
// so the phase velocity drops slightly below c as k̃Δx grows.
export const numericalWavenumber = (w: number, dx: number, dt: number) =>
  (2 / dx) * Math.asin(Math.min(1, (dx / (C0 * dt)) * Math.sin((w * dt) / 2)));

// Materials. Id 0 is always plain air. A fluid cell may be an equivalent fluid
// for a porous layer (used for the audience): flow resistivity σ and porosity φ
// in the Rayleigh model,
//   (ρ/φ)·∂v/∂t + σv = −∇p,   (φ/ρc²)·∂p/∂t = −∇·v,
// with v the volume-averaged velocity. A solid cell presents a locally reacting
// impedance Z(s) = R + sM + K/s to every air face that touches it; a rigid cell
// is Z = ∞.
export type Material =
  | { kind: 'fluid'; resistivity: number; porosity: number } // σ in Pa·s/m², φ in (0, 1]
  | { kind: 'solid'; r: number; m: number; k: number } // Pa·s/m, kg/m², Pa/m
  | { kind: 'rigid' };

export const AIR: Material = { kind: 'fluid', resistivity: 0, porosity: 1 };
export const RIGID: Material = { kind: 'rigid' };
export const MAX_MATERIALS = 8;

export interface Pml {
  left: number; // depth in cells; 0 means a rigid outer wall on that side
  right: number;
  bottom: number;
  top: number;
}

export interface GridSpec {
  nx: number;
  ny: number;
  dx: number;
  pml: Pml;
  // Wrap x with a vertical shift: the right neighbour of (nx − 1, j) is (0, j + shift).
  // A staircase with one row per period is periodic this way.
  periodic?: { shift: number };
  materials: Material[];
  cells: Uint8Array; // material id per cell
}

export interface SourceSpec {
  weights: Float32Array; // per cell, multiplies the signal
  signal: Float32Array; // pressure added per step, sample n injected during step n
}

// --------------------------------------------------------------------- PML

// Split-field (Berenger) PML: p = px + py, each part damped only by the σ of
// its own axis, ∂px/∂t + σx·px = −ρc²·∂vx/∂x, ∂vx/∂t + σx·vx = −∂p/∂x / ρ.
// Polynomial grading σ(d) = σmax·dᵐ over depth d ∈ [0, 1], with σmax chosen for
// a theoretical normal-incidence reflection R0 from the layer.
export const PML_ORDER = 3;
export const PML_REFLECTION = 1e-5;

export const pmlSigmaMax = (cells: number, dx: number) =>
  ((PML_ORDER + 1) * C0 * Math.log(1 / PML_REFLECTION)) / (2 * cells * dx);

// σ along one axis at cell centres (x = (i + ½)Δx) and at the faces after them (x = (i + 1)Δx).
export const pmlProfile = (count: number, low: number, high: number, dx: number) => {
  const centre = new Float64Array(count);
  const face = new Float64Array(count);
  const graded = (cells: number, depth: number) => pmlSigmaMax(cells, dx) * Math.min(depth / cells, 1) ** PML_ORDER;
  const at = (x: number) => {
    let s = 0;
    if (low > 0 && x < low) s = graded(low, low - x);
    if (high > 0 && x > count - high) s = Math.max(s, graded(high, x - (count - high)));
    return s;
  };
  for (let i = 0; i < count; i++) {
    centre[i] = at(i + 0.5);
    face[i] = at(i + 1);
  }
  return { centre, face };
};

// ------------------------------------------------------- boundary impedance

// Coefficients of the impedance-face update. On a face between an air cell
// (pressure p) and a solid, with w the velocity into the solid and u its
// displacement, the half-cell momentum balance
//   ρ_f (w⁺ − w⁻)/Δt = (2/Δx)·(p − p_face),   p_face = R w̄ + M (w⁺ − w⁻)/Δt + K ū
// with w̄ = (w⁺ + w⁻)/2 and ū = u⁻ + Δt·w̄/2 (trapezoidal rule) gives
//   w⁺ = a·w⁻ + b·(p − K u⁻),   u⁺ = u⁻ + Δt (w⁺ + w⁻)/2.
// The trapezoidal rule maps the passive impedance to a passive discrete one,
// so the update is stable for any R, M, K ≥ 0. ρ_f is the density of the
// fluid half-cell: ρ in air, ρ/φ in a porous layer. Using ρ there would let the
// porous cell's stiffness ρc²/φ outrun the face, which is unstable.
export const impedanceCoefficients = (r: number, m: number, k: number, dt: number, dx: number, invPorosity = 1) => {
  const inertia = (RHO0 * invPorosity) / dt + (2 * m) / (dx * dt);
  const loss = (r + (k * dt) / 2) / dx;
  return { a: (inertia - loss) / (inertia + loss), b: 2 / dx / (inertia + loss), k };
};

// Packed per-material constants shared with the shader: [kind, c0, c1, c2] with
//   fluid: [0, σ/ρ, 1/φ, 0]
//   solid: [1, (R + KΔt/2)/Δx, 2M/(ΔxΔt), K], from which each face builds a, b
//          with the density of the fluid cell beside it
//   rigid: [2, 0, 0, 0]
export const packMaterials = (materials: Material[], dt: number, dx: number) => {
  if (materials.length > MAX_MATERIALS) throw new Error(`at most ${MAX_MATERIALS} materials`);
  const out = new Float32Array(4 * MAX_MATERIALS);
  materials.forEach((mat, id) => {
    const o = 4 * id;
    if (mat.kind === 'fluid') {
      out[o] = 0;
      out[o + 1] = mat.resistivity / RHO0;
      out[o + 2] = 1 / mat.porosity;
    } else if (mat.kind === 'solid') {
      out[o] = 1;
      out[o + 1] = (mat.r + (mat.k * dt) / 2) / dx;
      out[o + 2] = (2 * mat.m) / (dx * dt);
      out[o + 3] = mat.k;
    } else {
      out[o] = 2;
    }
  });
  return out;
};

// ------------------------------------------------------------- CPU solver

const FLUID = 0; // kinds as packed by packMaterials; 1 is an impedance solid
const RIGID_KIND = 2;

export class CpuFdtd {
  readonly nx: number;
  readonly ny: number;
  readonly n: number;
  readonly dx: number;
  readonly dt: number;
  readonly px: Float64Array;
  readonly py: Float64Array;
  readonly vx: Float64Array;
  readonly vy: Float64Array;
  readonly ux: Float64Array;
  readonly uy: Float64Array;
  steps = 0;

  // Pressure before the last step, for the discrete energy.
  private readonly pPrev: Float64Array;

  private readonly cells: Uint8Array;
  private readonly mat: Float32Array;
  private readonly sx: { centre: Float64Array; face: Float64Array };
  private readonly sy: { centre: Float64Array; face: Float64Array };
  private readonly periodic: boolean;
  private readonly shift: number;
  private sourceCells: number[] = [];
  private sourceWeights: number[] = [];
  private signal: Float32Array = new Float32Array(0);

  constructor(spec: GridSpec, courant = COURANT) {
    const { nx, ny, dx } = spec;
    this.nx = nx;
    this.ny = ny;
    this.n = nx * ny;
    this.dx = dx;
    this.dt = timeStep(dx, courant);
    this.cells = spec.cells;
    this.mat = packMaterials(spec.materials, this.dt, dx);
    this.periodic = spec.periodic !== undefined;
    this.shift = spec.periodic?.shift ?? 0;
    const { left, right, bottom, top } = spec.pml;
    this.sx = this.periodic ? pmlProfile(nx, 0, 0, dx) : pmlProfile(nx, left, right, dx);
    this.sy = pmlProfile(ny, bottom, top, dx);
    const zeros = () => new Float64Array(this.n);
    this.px = zeros();
    this.py = zeros();
    this.vx = zeros();
    this.vy = zeros();
    this.ux = zeros();
    this.uy = zeros();
    this.pPrev = zeros();
  }

  setSource(source: SourceSpec) {
    this.sourceCells = [];
    this.sourceWeights = [];
    source.weights.forEach((w, k) => {
      if (w !== 0) {
        this.sourceCells.push(k);
        this.sourceWeights.push(w);
      }
    });
    this.signal = source.signal;
  }

  pressure(k: number) {
    return this.px[k] + this.py[k];
  }

  private kind(id: number) {
    return this.mat[4 * id];
  }

  // Cell to the right of (i, j), or −1 if outside the domain (a rigid wall).
  private right(i: number, j: number) {
    if (i < this.nx - 1) return j * this.nx + i + 1;
    if (!this.periodic) return -1;
    const jj = j + this.shift;
    return jj >= 0 && jj < this.ny ? jj * this.nx : -1;
  }

  // Face index holding the vx to the left of cell (i, j), or −1 for a rigid wall.
  private leftFace(i: number, j: number) {
    if (i > 0) return j * this.nx + i - 1;
    if (!this.periodic) return -1;
    const jj = j - this.shift;
    return jj >= 0 && jj < this.ny ? jj * this.nx + this.nx - 1 : -1;
  }

  // One velocity component across the face between cells a and b (b on the
  // positive side). Returns the new velocity and updates the displacement.
  private face(v: number, a: number, b: number, sigma: number, disp: Float64Array, f: number) {
    const ma = this.cells[a];
    const mb = b < 0 ? -1 : this.cells[b];
    const ka = this.kind(ma);
    const kb = mb < 0 ? RIGID_KIND : this.kind(mb);
    const dt = this.dt;
    if (ka === FLUID && kb === FLUID) {
      // (ρ/φ)·dv/dt + σv = −∇p, plus the PML damping. On a face between air and
      // a porous cell the density is the larger of the two: the average would
      // let the porous cell's stiffness ρc²/φ outrun the CFL limit (wave speed
      // √(2/(1 + φ))·c at the interface). Crank–Nicolson in the drag keeps the
      // step second order and stable however stiff it is.
      const inertia = Math.max(this.mat[4 * ma + 2], this.mat[4 * mb + 2]); // ρ_face/ρ
      const gamma = sigma + (0.5 * (this.mat[4 * ma + 1] + this.mat[4 * mb + 1])) / inertia;
      const grad = (this.pressure(b) - this.pressure(a)) / this.dx;
      const h = 0.5 * gamma * dt;
      return ((1 - h) * v - (dt / (RHO0 * inertia)) * grad) / (1 + h);
    }
    if (ka !== FLUID && kb !== FLUID) return 0;
    // One side is air: w is the velocity into the wall.
    const airLow = ka === FLUID;
    const wallId = airLow ? mb : ma;
    if (wallId < 0 || this.kind(wallId) === RIGID_KIND) return 0;
    const sign = airLow ? 1 : -1;
    const fluid = airLow ? a : b;
    const p = this.pressure(fluid);
    const o = 4 * wallId;
    const inertia = (RHO0 * this.mat[4 * this.cells[fluid] + 2]) / dt + this.mat[o + 2];
    const loss = this.mat[o + 1];
    const ca = (inertia - loss) / (inertia + loss);
    const cb = 2 / this.dx / (inertia + loss);
    const w = sign * v;
    const u = disp[f];
    const next = ca * w + cb * (p - this.mat[o + 3] * u);
    disp[f] = u + 0.5 * dt * (next + w);
    return sign * next;
  }

  step() {
    const { nx, ny, dt, dx } = this;
    const kappa = RHO0 * C0 * C0;

    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        this.vx[k] = this.face(this.vx[k], k, this.right(i, j), this.sx.face[i], this.ux, k);
        const up = j < ny - 1 ? k + nx : -1;
        this.vy[k] = this.face(this.vy[k], k, up, this.sy.face[j], this.uy, k);
      }
    }

    const s = this.steps < this.signal.length ? this.signal[this.steps] : 0;
    for (let k = 0; k < this.n; k++) this.pPrev[k] = this.px[k] + this.py[k];
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        const id = this.cells[k];
        if (this.kind(id) !== FLUID) {
          this.px[k] = 0;
          this.py[k] = 0;
          continue;
        }
        const lf = this.leftFace(i, j);
        const divx = (this.vx[k] - (lf < 0 ? 0 : this.vx[lf])) / dx;
        const divy = (this.vy[k] - (j > 0 ? this.vy[k - nx] : 0)) / dx;
        const ax = 0.5 * this.sx.centre[i] * dt;
        const ay = 0.5 * this.sy.centre[j] * dt;
        const stiff = kappa * this.mat[4 * id + 2]; // ρc²/φ
        this.px[k] = ((1 - ax) * this.px[k] - stiff * dt * divx) / (1 + ax);
        this.py[k] = ((1 - ay) * this.py[k] - stiff * dt * divy) / (1 + ay);
      }
    }
    for (let q = 0; q < this.sourceCells.length; q++) this.px[this.sourceCells[q]] += this.sourceWeights[q] * s;
    this.steps++;
  }

  // Run `steps` steps, recording p at each probe after every step: out[n·probes + q].
  run(steps: number, probes: number[]) {
    const out = new Float32Array(steps * probes.length);
    for (let n = 0; n < steps; n++) {
      this.step();
      for (let q = 0; q < probes.length; q++) out[n * probes.length + q] = this.pressure(probes[q]);
    }
    return out;
  }

  // Acoustic energy per unit depth in the form the leapfrog scheme conserves
  // exactly in a closed lossless box: ½Σ(pⁿ·pⁿ⁺¹/ρc² + ρ|vⁿ⁺½|²)·Δx², valid
  // between steps once no source is injecting. Plain air only.
  energy() {
    let e = 0;
    const kappa = RHO0 * C0 * C0;
    for (let k = 0; k < this.n; k++) {
      e += (this.pPrev[k] * this.pressure(k)) / kappa + RHO0 * (this.vx[k] * this.vx[k] + this.vy[k] * this.vy[k]);
    }
    return 0.5 * e * this.dx * this.dx;
  }
}

// ------------------------------------------------------------- grid helpers

export const cellIndex = (spec: { nx: number }, i: number, j: number) => j * spec.nx + i;

// Cell containing the point (x, y) in metres.
export const cellAt = (spec: { nx: number; dx: number }, x: number, y: number) =>
  Math.floor(y / spec.dx) * spec.nx + Math.floor(x / spec.dx);

export const cellCentre = (spec: { nx: number; dx: number }, k: number) => ({
  x: ((k % spec.nx) + 0.5) * spec.dx,
  y: (Math.floor(k / spec.nx) + 0.5) * spec.dx,
});

export const emptyGrid = (nx: number, ny: number, dx: number, pml: number | Pml): GridSpec => ({
  nx,
  ny,
  dx,
  pml: typeof pml === 'number' ? { left: pml, right: pml, bottom: pml, top: pml } : pml,
  materials: [AIR],
  cells: new Uint8Array(nx * ny),
});
