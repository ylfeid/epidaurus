// The theatre as a 2D cross-section along its axis: stage side, orchestra,
// drainage passage, lower cavea, diazoma, upper cavea. Every dimension carries
// its source; the ones that are assumptions say so. build() rasterizes the
// profile onto an FDTD grid for one of three variants (stepped seat rows, a
// smooth slope through the tread centres, stepped with a seated audience).
import { AIR, cellIndex, type GridSpec, type Material } from './fdtd.ts';
import { AUDIENCE_HEIGHT, RINDEL_AUDIENCE, RINDEL_STONE, fitLayer, fitSolid } from './materials.ts';

export interface Dimension {
  value: number; // metres (or a count)
  source: string;
  assumed?: boolean;
}

export interface SeatRows {
  count: number;
  riser: Dimension;
  tread: Dimension;
}

export interface TheatreDimensions {
  id: string;
  label: string;
  orchestraRadius: Dimension; // to the outer edge of the stone threshold
  passage: Dimension; // threshold to the first seat step, at the centre line
  lower: SeatRows;
  diazoma: Dimension;
  upper: SeatRows;
  proskenionHeight: Dimension;
  proskenionDepth: Dimension;
}

export const SOURCES = {
  dorpfeld: 'Dörpfeld & Reisch 1896, pp. 123–127',
  rindel: 'Rindel 2025, Table I',
  lokki: 'Lokki et al. 2013',
  wiki: 'Wikipedia (unsourced; no primary source found)',
} as const;

const RINDEL_LOWER_RISER = 0.35;
const RINDEL_MEAN_RISER = 0.38; // phase 2, all 55 rows
// Upper riser such that the 55-row mean is Rindel's 0.38 m: (55·0.38 − 34·0.35)/21.
const RINDEL_UPPER_RISER = (55 * RINDEL_MEAN_RISER - 34 * RINDEL_LOWER_RISER) / 21;

const common = {
  orchestraRadius: { value: 10.15, source: `${SOURCES.dorpfeld}: 9.77 m earth floor + 0.38 m limestone threshold` },
  passage: { value: 2.1, source: `${SOURCES.dorpfeld}: 2.10 m at the nine central stairways` },
  diazoma: { value: 1.82, source: SOURCES.wiki, assumed: true },
  proskenionHeight: { value: 3.53, source: `${SOURCES.dorpfeld}: reconstructed from the colonnade, matches Vitruvius` },
  proskenionDepth: { value: 2.0, source: 'assumed; the skene behind it is not modelled', assumed: true },
};

export const DIMENSIONS: TheatreDimensions[] = [
  {
    id: 'rindel',
    label: 'Rindel 2025',
    ...common,
    lower: {
      count: 34,
      riser: { value: RINDEL_LOWER_RISER, source: `${SOURCES.rindel}, phase 1` },
      tread: { value: 0.75, source: SOURCES.rindel },
    },
    upper: {
      count: 21,
      riser: { value: RINDEL_UPPER_RISER, source: `derived: 55-row mean of 0.38 m in ${SOURCES.rindel}, phase 2` },
      tread: { value: 0.75, source: SOURCES.rindel },
    },
  },
  {
    id: 'lokki',
    label: 'Lokki 2013 survey',
    ...common,
    lower: {
      count: 34,
      riser: { value: 0.367, source: SOURCES.lokki },
      tread: { value: 0.746, source: SOURCES.lokki },
    },
    upper: {
      count: 21,
      riser: { value: 0.367, source: `${SOURCES.lokki} (lower cavea, assumed for the upper)`, assumed: true },
      tread: { value: 0.746, source: `${SOURCES.lokki} (lower cavea, assumed for the upper)`, assumed: true },
    },
  },
];

// Seated ear height above the seat, and source height above the floor (Lokki
// et al. put their orchestra source at 1.5 m).
export const EAR_HEIGHT = 0.8;
export const SOURCE_HEIGHT = 1.5;

export const VARIANTS = ['stepped', 'smooth', 'audience'] as const;
export type Variant = (typeof VARIANTS)[number];

export const VARIANT_LABEL: Record<Variant, string> = {
  stepped: 'stepped rows',
  smooth: 'smooth slope',
  audience: 'with audience',
};

export type SourcePreset = 'centre' | 'front' | 'logeion';

export const SOURCE_LABEL: Record<SourcePreset, string> = {
  centre: 'orchestra centre',
  front: 'before the proskenion',
  logeion: 'on the proskenion',
};

export interface TheatreOptions {
  dims: TheatreDimensions;
  dx: number;
  proskenion: boolean;
  // Cut the domain above the diazoma (lower cavea only), for the 1 cm grid.
  lowerOnly: boolean;
}

export interface Row {
  n: number; // 1-based, 1–34 lower, 35–55 upper
  x0: number; // front edge (towards the orchestra), m
  x1: number; // back edge
  y: number; // tread top, m
}

export interface Profile {
  rows: Row[];
  riserLower: number; // snapped to the grid
  treadLower: number;
  riserUpper: number;
  treadUpper: number;
  firstRow: number; // x of the first step
  diazoma: [number, number];
  top: number; // x where the last tread ends
  topHeight: number;
  orchestraEdge: number;
}

// Snap a length to a whole number of cells (at least one).
const snap = (v: number, dx: number) => Math.max(1, Math.round(v / dx)) * dx;

// The stepped profile, with every riser and tread a whole number of cells so
// the rows stay exactly periodic on the grid.
export const profile = (o: TheatreOptions): Profile => {
  const { dims, dx } = o;
  const riserLower = snap(dims.lower.riser.value, dx);
  const treadLower = snap(dims.lower.tread.value, dx);
  const riserUpper = snap(dims.upper.riser.value, dx);
  const treadUpper = snap(dims.upper.tread.value, dx);
  const orchestraEdge = snap(dims.orchestraRadius.value, dx);
  const firstRow = orchestraEdge + snap(dims.passage.value, dx);
  const rows: Row[] = [];
  let x = firstRow;
  let y = 0;
  for (let i = 0; i < dims.lower.count; i++) {
    y += riserLower;
    rows.push({ n: i + 1, x0: x, x1: x + treadLower, y });
    x += treadLower;
  }
  const diazoma: [number, number] = [x, x + snap(dims.diazoma.value, dx)];
  x = diazoma[1];
  if (!o.lowerOnly) {
    for (let i = 0; i < dims.upper.count; i++) {
      y += riserUpper;
      rows.push({ n: dims.lower.count + i + 1, x0: x, x1: x + treadUpper, y });
      x += treadUpper;
    }
  }
  return { rows, riserLower, treadLower, riserUpper, treadUpper, firstRow, diazoma, top: x, topHeight: y, orchestraEdge };
};

// Ground height of the stepped profile at x (orchestra floor at 0).
export const steppedHeight = (p: Profile, x: number) => {
  if (x < p.firstRow) return 0;
  // Last row whose front edge is at or before x.
  let lo = 0;
  let hi = p.rows.length - 1;
  if (x >= p.rows[hi].x0) return p.rows[hi].y;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (p.rows[mid].x0 <= x) lo = mid;
    else hi = mid;
  }
  return p.rows[lo].y;
};

// The smooth variant: piecewise linear through the tread centres, so a
// listener's ear is the same height above the surface in both variants. Each
// flight starts half a tread before its first step and levels off at its last
// tread centre (the diazoma and the top stay flat).
export const smoothHeight = (p: Profile, x: number) => {
  const flights = [p.rows.filter((r) => r.x0 < p.diazoma[0]), p.rows.filter((r) => r.x0 >= p.diazoma[1])];
  let h = steppedHeight(p, x);
  for (const f of flights) {
    if (f.length === 0) continue;
    const t = f[0].x1 - f[0].x0;
    const start = { x: f[0].x0 - t / 2, y: f[0].y - (f.length > 1 ? f[1].y - f[0].y : f[0].y) };
    const pts = [start, ...f.map((r) => ({ x: (r.x0 + r.x1) / 2, y: r.y }))];
    const last = pts[pts.length - 1];
    if (x < start.x || x > last.x) continue;
    for (let k = 1; k < pts.length; k++) {
      if (x <= pts[k].x) {
        const a = pts[k - 1];
        const b = pts[k];
        h = a.y + ((x - a.x) / (b.x - a.x)) * (b.y - a.y);
        break;
      }
    }
  }
  return h;
};

export interface Layout {
  grid: GridSpec;
  profile: Profile;
  origin: { x: number; y: number }; // world coordinates of cell (0, 0)'s corner
  materials: { stone: Material; audience: Material };
  pml: number;
}

const PML_CELLS = 32;
const GROUND = 0.12; // solid below the floor, m
const SKY = 3.5; // air above the top row's ears, m
const STAGE_MARGIN = 5; // air behind the stage edge, m

// Material fits are deterministic and cheap, but not free; do them once.
let fits: { stone: Material; audience: Material } | null = null;
export const theatreMaterials = () => {
  fits ??= { stone: fitSolid(RINDEL_STONE).material, audience: fitLayer(RINDEL_AUDIENCE, AUDIENCE_HEIGHT).material };
  return fits;
};

export const STONE_ID = 1;
export const AUDIENCE_ID = 2;

// Extent of the grid: the stage margin, the cavea, sky above the top row, and
// the absorbing layers, with cell (0, 0)'s corner at `origin`.
export const domain = (o: TheatreOptions, p: Profile = profile(o)) => {
  const { dx } = o;
  const pml = PML_CELLS;
  const prosk = snap(o.dims.proskenionDepth.value, dx);
  const stageEdge = -p.orchestraEdge - (o.proskenion ? prosk : 0);
  const xMin = stageEdge - STAGE_MARGIN - pml * dx;
  const xMax = p.top + (o.lowerOnly ? 2 : 1.5) + pml * dx;
  const yMin = -GROUND;
  const yMax = p.topHeight + EAR_HEIGHT + SKY + pml * dx;
  return { origin: { x: xMin, y: yMin }, nx: Math.ceil((xMax - xMin) / dx), ny: Math.ceil((yMax - yMin) / dx), pml };
};

export const build = (o: TheatreOptions, variant: Variant): Layout => {
  const { dx } = o;
  const p = profile(o);
  const { origin, nx, ny, pml } = domain(o, p);
  const xMin = origin.x;
  const yMin = origin.y;
  const prosk = snap(o.dims.proskenionDepth.value, dx);
  const mats = theatreMaterials();
  const grid: GridSpec = {
    nx,
    ny,
    dx,
    pml: { left: pml, right: pml, bottom: 0, top: pml },
    materials: [AIR, mats.stone, mats.audience],
    cells: new Uint8Array(nx * ny),
  };
  const height = variant === 'smooth' ? smoothHeight : steppedHeight;
  const proskHeight = o.dims.proskenionHeight.value;
  for (let i = 0; i < nx; i++) {
    const x = xMin + (i + 0.5) * dx;
    const ground = height(p, x);
    const block = o.proskenion && x < -p.orchestraEdge && x >= -p.orchestraEdge - prosk ? proskHeight : 0;
    const top = Math.max(ground, block);
    for (let j = 0; j < ny; j++) {
      const y = yMin + (j + 0.5) * dx;
      if (y < top) grid.cells[cellIndex(grid, i, j)] = STONE_ID;
    }
  }
  if (variant === 'audience') {
    for (const r of p.rows) {
      const i0 = Math.round((r.x0 - xMin) / dx);
      const i1 = Math.round((r.x1 - xMin) / dx);
      const j0 = Math.round((r.y - yMin) / dx);
      const j1 = Math.round((r.y + AUDIENCE_HEIGHT - yMin) / dx);
      for (let i = i0; i < i1; i++) {
        for (let j = j0; j < j1; j++) {
          const k = cellIndex(grid, i, j);
          if (grid.cells[k] === 0) grid.cells[k] = AUDIENCE_ID;
        }
      }
    }
  }
  return { grid, profile: p, origin: { x: xMin, y: yMin }, materials: mats, pml };
};

// ------------------------------------------------------------- positions

export const toCell = (l: Pick<Layout, 'grid' | 'origin'>, x: number, y: number) =>
  cellIndex(
    l.grid,
    Math.min(Math.max(Math.floor((x - l.origin.x) / l.grid.dx), 0), l.grid.nx - 1),
    Math.min(Math.max(Math.floor((y - l.origin.y) / l.grid.dx), 0), l.grid.ny - 1),
  );

// A seated ear (or mouth) above the centre of row n's tread.
export const seat = (p: Profile, n: number) => {
  const r = p.rows[Math.min(Math.max(n, 1), p.rows.length) - 1];
  return { x: (r.x0 + r.x1) / 2, y: r.y + EAR_HEIGHT };
};

export const sourcePosition = (o: TheatreOptions, p: Profile, preset: SourcePreset) => {
  if (preset === 'centre') return { x: 0, y: SOURCE_HEIGHT };
  // Rindel's position C: 2 m in front of the proskenion.
  if (preset === 'front') return { x: -p.orchestraEdge + 2, y: SOURCE_HEIGHT };
  const depth = snap(o.dims.proskenionDepth.value, o.dx);
  return { x: -p.orchestraEdge - depth / 2, y: o.dims.proskenionHeight.value + SOURCE_HEIGHT };
};

export const distance = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y);
