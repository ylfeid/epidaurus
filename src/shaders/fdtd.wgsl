// One FDTD step of linear acoustics on the staggered grid: the velocity update
// (with impedance faces, porous drag and PML), the pressure update (with the
// soft source), then the probes. src/physics/fdtd.ts (CpuFdtd) is the reference
// for every branch here.
//
// p[k] = (px, py), the PML split of the pressure at cell k = j·nx + i.
// v[k] = (vx, vy) on the faces after cell k in x and in y.
// u[k] = wall displacement on those faces, used only where air meets a solid.

struct Params {
  nx: u32,
  ny: u32,
  periodic: u32,     // 1 wraps x, with the vertical shift below
  shift: i32,
  dt: f32,
  dx: f32,
  rho: f32,
  kappa: f32,        // ρc²
  probeCount: u32,
  signalLength: u32,
  _pad0: u32,
  _pad1: u32,
}

// Per material: fluid [0, σ/ρ, 1/φ, 0], solid [1, (R + KΔt/2)/Δx, 2M/(ΔxΔt), K],
// rigid [2, 0, 0, 0].
struct Materials {
  m: array<vec4f, 8>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> M: Materials;
@group(0) @binding(2) var<storage, read_write> p: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> v: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> u: array<vec2f>;
// Per cell: material id, and the source weight as f32 bits.
@group(0) @binding(5) var<storage, read> cells: array<vec2u>;
// PML σ: [0, nx) holds x (cell centre, face), [nx, nx + ny) holds y.
@group(0) @binding(6) var<storage, read> sigma: array<vec2f>;
@group(0) @binding(7) var<storage, read> signal: array<f32>;
// [0] is the step counter, then the probe cells.
@group(0) @binding(8) var<storage, read_write> control: array<u32>;
@group(0) @binding(9) var<storage, read_write> record: array<f32>;

const FLUID = 0.0;
const RIGID = 2.0;
const OUTSIDE = -1;

fn pressure(k: u32) -> f32 {
  let q = p[k];
  return q.x + q.y;
}

fn kindOf(k: i32) -> f32 {
  if (k < 0) { return RIGID; }
  return M.m[cells[u32(k)].x].x;
}

// Cell to the right of (i, j), or OUTSIDE for the rigid outer wall.
fn rightOf(i: i32, j: i32) -> i32 {
  let nx = i32(P.nx);
  if (i < nx - 1) { return j * nx + i + 1; }
  if (P.periodic == 0u) { return OUTSIDE; }
  let jj = j + P.shift;
  if (jj < 0 || jj >= i32(P.ny)) { return OUTSIDE; }
  return jj * nx;
}

// Face holding the vx to the left of (i, j), or OUTSIDE.
fn leftFace(i: i32, j: i32) -> i32 {
  let nx = i32(P.nx);
  if (i > 0) { return j * nx + i - 1; }
  if (P.periodic == 0u) { return OUTSIDE; }
  let jj = j - P.shift;
  if (jj < 0 || jj >= i32(P.ny)) { return OUTSIDE; }
  return jj * nx + nx - 1;
}

struct FaceOut {
  v: f32,
  u: f32,
}

// One velocity component across the face between cells a and b (b on the
// positive side), with the face's PML σ and wall displacement.
fn face(vel: f32, a: i32, b: i32, s: f32, disp: f32) -> FaceOut {
  let ka = kindOf(a);
  let kb = kindOf(b);
  let dt = P.dt;
  if (ka == FLUID && kb == FLUID) {
    let ma = M.m[cells[u32(a)].x];
    let mb = M.m[cells[u32(b)].x];
    let inertia = max(ma.z, mb.z); // larger density on air/porous faces, for the CFL limit
    let gamma = s + 0.5 * (ma.y + mb.y) / inertia;
    let grad = (pressure(u32(b)) - pressure(u32(a))) / P.dx;
    let h = 0.5 * gamma * dt;
    return FaceOut(((1.0 - h) * vel - dt / (P.rho * inertia) * grad) / (1.0 + h), disp);
  }
  if (ka != FLUID && kb != FLUID) { return FaceOut(0.0, disp); }
  // One side is air: w is the velocity into the wall.
  let airLow = ka == FLUID;
  var wall = b;
  var air = a;
  var sign = 1.0;
  if (!airLow) {
    wall = a;
    air = b;
    sign = -1.0;
  }
  if (kindOf(wall) == RIGID) { return FaceOut(0.0, disp); }
  let c = M.m[cells[u32(wall)].x];
  // Coefficients with the density of the fluid half-cell (ρ/φ in a porous layer).
  let inertia = P.rho * M.m[cells[u32(air)].x].z / dt + c.z;
  let ca = (inertia - c.y) / (inertia + c.y);
  let cb = 2.0 / P.dx / (inertia + c.y);
  let w = sign * vel;
  let next = ca * w + cb * (pressure(u32(air)) - c.w * disp);
  return FaceOut(sign * next, disp + 0.5 * dt * (next + w));
}

@compute @workgroup_size(16, 16)
fn velocity(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.nx || id.y >= P.ny) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let k = j * i32(P.nx) + i;
  var up = OUTSIDE;
  if (j < i32(P.ny) - 1) { up = k + i32(P.nx); }
  let vel = v[k];
  let disp = u[k];
  let fx = face(vel.x, k, rightOf(i, j), sigma[id.x].y, disp.x);
  let fy = face(vel.y, k, up, sigma[P.nx + id.y].y, disp.y);
  v[k] = vec2f(fx.v, fy.v);
  u[k] = vec2f(fx.u, fy.u);
}

@compute @workgroup_size(16, 16)
fn pressureStep(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.nx || id.y >= P.ny) { return; }
  let i = i32(id.x);
  let j = i32(id.y);
  let k = u32(j) * P.nx + id.x;
  let cell = cells[k];
  let mat = M.m[cell.x];
  if (mat.x != FLUID) {
    p[k] = vec2f(0.0);
    return;
  }
  let lf = leftFace(i, j);
  var left = 0.0;
  if (lf >= 0) { left = v[u32(lf)].x; }
  var below = 0.0;
  if (j > 0) { below = v[k - P.nx].y; }
  let here = v[k];
  let divx = (here.x - left) / P.dx;
  let divy = (here.y - below) / P.dx;
  let ax = 0.5 * sigma[id.x].x * P.dt;
  let ay = 0.5 * sigma[P.nx + id.y].x * P.dt;
  let stiff = P.kappa * mat.z;
  var q = p[k];
  q.x = ((1.0 - ax) * q.x - stiff * P.dt * divx) / (1.0 + ax);
  q.y = ((1.0 - ay) * q.y - stiff * P.dt * divy) / (1.0 + ay);
  let n = control[0];
  if (n < P.signalLength) { q.x += bitcast<f32>(cell.y) * signal[n]; }
  p[k] = q;
}

// Records p at every probe for this step, then advances the step counter.
// A single workgroup, so the barrier orders the reads of control[0] before the write.
@compute @workgroup_size(64)
fn probe(@builtin(local_invocation_index) lid: u32) {
  let n = control[0];
  if ((n + 1u) * P.probeCount <= arrayLength(&record)) {
    for (var q = lid; q < P.probeCount; q += 64u) {
      record[n * P.probeCount + q] = pressure(control[1u + q]);
    }
  }
  storageBarrier();
  workgroupBarrier();
  if (lid == 0u) { control[0] = n + 1u; }
}
