// Theatre runs: one source, every seat probed at once. prepareRun() sets up a
// run for any solver (the lab drives GpuFdtd itself so it can draw the field);
// runTheatre() goes through a Runner; analyse() turns recordings into the
// quantities the lab and the README show.
import { C0, maxFrequency, timeStep, type SourceSpec } from './fdtd.ts';
import { sampleSignal, zeroMassPulse } from './analytic.ts';
import { bandMean, clarity, levelReFreeField, pointResponse, type Recording } from './acoustics.ts';
import { build, distance, seat, toCell, type Layout, type TheatreOptions, type Variant } from './theatre.ts';
import type { Runner } from './cases.ts';

export interface Point {
  x: number;
  y: number;
}

export interface PreparedRun {
  layout: Layout;
  source: SourceSpec;
  sourcePos: Point;
  probes: number[]; // one per row, row n at index n − 1
  seats: Point[];
  steps: number;
  fs: number;
  fMax: number;
}

// Cells per wavelength at the top of the analysed band.
export const PPW = 8;

// Long enough for the direct sound to reach the far end of the cavea and the
// backscatter to come back down to the front rows.
export const runDuration = (o: TheatreOptions) => (o.lowerOnly ? 0.26 : 0.36);

export const prepareRun = (o: TheatreOptions, variant: Variant, sourcePos: Point, duration = runDuration(o)): PreparedRun => {
  const layout = build(o, variant);
  const dt = timeStep(o.dx);
  const steps = Math.ceil(duration / dt);
  const fMax = maxFrequency(o.dx, PPW);
  const weights = new Float32Array(layout.grid.nx * layout.grid.ny);
  weights[toCell(layout, sourcePos.x, sourcePos.y)] = 1;
  const seats = layout.profile.rows.map((r) => seat(layout.profile, r.n));
  return {
    layout,
    source: { weights, signal: sampleSignal(zeroMassPulse(fMax), dt, steps) },
    sourcePos,
    probes: seats.map((s) => toCell(layout, s.x, s.y)),
    seats,
    steps,
    fs: 1 / dt,
    fMax,
  };
};

export const recordingAt = (run: PreparedRun, record: Float32Array, row: number): Recording => {
  const q = run.probes.length;
  const data = new Float64Array(run.steps);
  for (let n = 0; n < run.steps; n++) data[n] = record[n * q + row - 1];
  return { signal: run.source.signal, data, fs: run.fs, dx: run.layout.grid.dx };
};

export const runTheatre = async (runner: Runner, run: PreparedRun) =>
  runner.run(run.layout.grid, run.source, run.probes, run.steps);

// Octave bands reported per row. The top band is dropped when the grid can't resolve it.
export const OCTAVE_BANDS = [125, 250, 500, 1000, 2000];

export interface RowAnalysis {
  row: number;
  distance: number;
  curve: { f: Float64Array; level: number[] };
  bands: number[]; // level re free field per octave band, dB
  c50: number; // dB, broadband (band-limited to fMax)
}

export const analyseRow = (run: PreparedRun, record: Float32Array, row: number, fLow = 63): RowAnalysis => {
  const rec = recordingAt(run, record, row);
  const r = distance(run.sourcePos, run.seats[row - 1]);
  const curve = levelReFreeField(rec, r, fLow, run.fMax);
  const bands = OCTAVE_BANDS.map((fc) =>
    fc * Math.SQRT2 <= run.fMax ? bandMean(curve, fc / Math.SQRT2, fc * Math.SQRT2) : NaN,
  );
  const c50 = clarity(pointResponse(rec, run.fMax), run.fs);
  return { row, distance: r, curve: { f: curve.f, level: Array.from(curve.level) }, bands, c50 };
};

// The direct path from source to seat leaves the slope at this grazing angle (degrees).
export const grazingAngle = (from: Point, to: Point, slope: number) =>
  ((Math.atan2(to.y - from.y, to.x - from.x) - slope) * 180) / Math.PI;

// Arrival time of the direct sound, s.
export const directDelay = (run: PreparedRun, row: number) => distance(run.sourcePos, run.seats[row - 1]) / C0;
