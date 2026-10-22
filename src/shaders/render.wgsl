// Draws the pressure field: a full-screen pass that maps each pixel to a grid
// cell through the view rectangle, colours air by pressure and solids by
// material, and dims the absorbing layers. The colour map `diverging` is
// generated from src/ui/colormaps.ts and prepended at load time.

struct View {
  nx: f32,
  ny: f32,
  x0: f32,       // cell coordinates of the canvas's bottom-left corner
  y0: f32,
  w: f32,        // cells across the canvas
  h: f32,
  gain: f32,     // 1/pressure at which the colour map is half saturated
  pml: f32,      // absorbing layer depth, cells
}

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> p: array<vec2f>;
@group(0) @binding(2) var<storage, read> cells: array<vec2u>;

const BACKGROUND = vec3f(0.075, 0.075, 0.075);
const STONE = vec3f(0.29, 0.275, 0.26);
const STONE_EDGE = vec3f(0.36, 0.345, 0.325);
const AUDIENCE = vec3f(0.6, 0.64, 0.42);

struct Out {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> Out {
  let corner = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var out: Out;
  out.pos = vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
  out.uv = corner; // y up
  return out;
}

fn index(x: i32, y: i32) -> u32 {
  return u32(clamp(y, 0, i32(V.ny) - 1)) * u32(V.nx) + u32(clamp(x, 0, i32(V.nx) - 1));
}

fn pressureAt(c: vec2f) -> f32 {
  // Bilinear between cell centres, ignoring solids (they hold zero).
  let q = c - 0.5;
  let b = floor(q);
  let t = q - b;
  let x = i32(b.x);
  let y = i32(b.y);
  let s00 = p[index(x, y)];
  let s10 = p[index(x + 1, y)];
  let s01 = p[index(x, y + 1)];
  let s11 = p[index(x + 1, y + 1)];
  return mix(mix(s00.x + s00.y, s10.x + s10.y, t.x), mix(s01.x + s01.y, s11.x + s11.y, t.x), t.y);
}

@fragment
fn fs(in: Out) -> @location(0) vec4f {
  let c = vec2f(V.x0, V.y0) + in.uv * vec2f(V.w, V.h);
  if (c.x < 0.0 || c.y < 0.0 || c.x >= V.nx || c.y >= V.ny) { return vec4f(BACKGROUND, 1.0); }
  let k = index(i32(c.x), i32(c.y));
  let mat = cells[k].x;
  if (mat == 1u) {
    // Lighten the stone along its surface so the steps read at any zoom.
    let above = cells[index(i32(c.x), i32(c.y) + 1)].x;
    var col = STONE;
    if (above != 1u) { col = STONE_EDGE; }
    return vec4f(col, 1.0);
  }
  let v = pressureAt(c) * V.gain;
  let t = 0.5 + 0.5 * sign(v) * (1.0 - exp(-abs(v)));
  var col = diverging(t);
  if (mat == 2u) { col = mix(col, AUDIENCE, 0.28); }
  // Dim the absorbing layers.
  let edge = min(min(c.x, V.nx - c.x), V.ny - c.y);
  if (edge < V.pml && c.y > 0.0) { col *= 0.55 + 0.45 * (edge / V.pml); }
  return vec4f(col, 1.0);
}
