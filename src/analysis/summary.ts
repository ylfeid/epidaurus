// Collects every computed result into plain JSON: what the lab exports and
// scripts/figures.ts turns into the README's tables and figures.
import { OCTAVE_BANDS, type RowAnalysis } from '../physics/experiments.ts';
import { VARIANTS, profile, sourcePosition, type SourcePreset, type TheatreOptions, type Variant } from '../physics/theatre.ts';
import { period, type BandPoint, type RowShape } from '../physics/rows.ts';
import { maxFrequency } from '../physics/fdtd.ts';

type Path = 'stage' | 'noise';

export interface SummaryInput {
  options: TheatreOptions;
  sourcePreset: SourcePreset;
  noiseRow: number;
  analyse: (v: Variant, path: Path, row: number) => RowAnalysis | null;
  result: (v: Variant, path: Path) => { run: { probes: number[] } } | null;
  bloch: BandPoint[] | null;
  blochShape: RowShape | null;
  strip: { f: ArrayLike<number>; stepped: number[]; smooth: number[]; theta: number } | null;
}

// Rows whose full spectra are kept.
export const CURVE_ROWS = [5, 15, 25, 34, 45, 55];

const round = (v: number, d = 2) => (Number.isFinite(v) ? Math.round(v * 10 ** d) / 10 ** d : null);

export const summarize = (s: SummaryInput) => {
  const o = s.options;
  const p = profile(o);
  const out = {
    scene: {
      dims: o.dims.id,
      dx: o.dx,
      lowerOnly: o.lowerOnly,
      proskenion: o.proskenion,
      source: s.sourcePreset,
      sourcePosition: sourcePosition(o, p, s.sourcePreset),
      noiseRow: s.noiseRow,
      fMax: maxFrequency(o.dx, 8),
      rows: p.rows.length,
      riserLower: p.riserLower,
      treadLower: p.treadLower,
      riserUpper: p.riserUpper,
      treadUpper: p.treadUpper,
      bands: OCTAVE_BANDS,
    },
    variants: {} as Record<string, Record<string, unknown>>,
    bloch: s.bloch && s.blochShape ? { shape: s.blochShape, period: period(s.blochShape), points: s.bloch.map((b) => ({ k: round(b.k, 4), f: round(b.f, 1), strength: round(b.strength, 1) })) } : null,
    strip: s.strip
      ? { theta: s.strip.theta, f: Array.from(s.strip.f, (v) => round(v, 1)), stepped: s.strip.stepped.map((v) => round(v)), smooth: s.strip.smooth.map((v) => round(v)) }
      : null,
  };
  for (const v of VARIANTS) {
    const entry: Record<string, unknown> = {};
    for (const path of ['stage', 'noise'] as Path[]) {
      const r = s.result(v, path);
      if (!r) continue;
      const rows = [];
      const curves: Record<number, { f: (number | null)[]; level: (number | null)[] }> = {};
      for (let n = 1; n <= r.run.probes.length; n++) {
        const a = s.analyse(v, path, n)!;
        rows.push({ row: n, distance: round(a.distance), bands: a.bands.map((b) => round(b)), c50: round(a.c50) });
        if (CURVE_ROWS.includes(n)) curves[n] = { f: Array.from(a.curve.f, (f) => round(f, 1)), level: a.curve.level.map((l) => round(l)) };
      }
      entry[path] = { rows, curves };
    }
    out.variants[v] = entry;
  }
  return out;
};

export type Summary = ReturnType<typeof summarize>;
