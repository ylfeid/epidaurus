// Turns the lab's exported results into the README's figures and tables:
//   docs/results.json   input: window.epidaurus.exportResults() from the lab after
//                       "Compute A/B", "Compute dispersion" and "Compute transmission"
//   docs/*.svg          figures
//   docs/results.md     tables
// Usage: npm run figures
import { readFileSync, writeFileSync } from 'node:fs';
import { smallMultiples, PALETTE, type Line, type Panel } from '../src/analysis/svgplot.ts';
import { C0 } from '../src/physics/fdtd.ts';
import { foldedSoundLine, gratingMarks } from '../src/physics/rows.ts';
import type { Summary } from '../src/analysis/summary.ts';

const root = new URL('..', import.meta.url).pathname;
const data: Summary = JSON.parse(readFileSync(`${root}docs/results.json`, 'utf8'));
const scene = data.scene;

type Variant = 'stepped' | 'smooth' | 'audience';
const VARIANTS: Variant[] = ['stepped', 'smooth', 'audience'];
const NAME: Record<Variant, string> = { stepped: 'Stepped rows', smooth: 'Smooth slope', audience: 'With audience' };
const COLOR: Record<Variant, string> = { stepped: PALETTE.series[1], smooth: PALETTE.neutral, audience: PALETTE.series[2] };

interface RowEntry {
  row: number;
  distance: number;
  bands: (number | null)[];
  c50: number | null;
}
interface PathEntry {
  rows: RowEntry[];
  curves: Record<string, { f: (number | null)[]; level: (number | null)[] }>;
}
const entry = (v: Variant, path: 'stage' | 'noise') => (data.variants[v] as Record<string, PathEntry> | undefined)?.[path];

const num = (v: number | null | undefined) => (v === null || v === undefined ? NaN : v);
const finite = (x: number[], y: number[]) => {
  const keep = x.map((_, k) => Number.isFinite(x[k]) && Number.isFinite(y[k]));
  return { x: x.filter((_, k) => keep[k]), y: y.filter((_, k) => keep[k]) };
};

// Log-frequency axis: plot log10(f), label in Hz.
const LOG_TICKS = [63, 100, 200, 500, 1000, 2000].map(Math.log10);
const hz = (v: number) => {
  const f = 10 ** v;
  return f >= 1000 ? `${+(f / 1000).toFixed(1)}k` : `${Math.round(f)}`;
};
const logRange: [number, number] = [Math.log10(63), Math.log10(scene.fMax)];

const shape = { riser: scene.riserLower, tread: scene.treadLower };
const d = Math.hypot(shape.riser, shape.tread);
const bandEdge = (() => {
  if (!data.bloch) return null;
  const edge = data.bloch.points.filter((b) => (b.k ?? 0) * d > 0.85 * Math.PI && (b.f ?? 0) < C0 / (2 * d) && (b.strength ?? -99) > -3);
  return edge.length ? Math.max(...edge.map((b) => b.f ?? 0)) : null;
})();
const markers = [
  { x: Math.log10(gratingMarks(shape, 0).backwardOnset), label: 'c/2d' },
  { x: Math.log10(gratingMarks(shape, 0).quarterWave), label: 'c/4h' },
  ...(bandEdge ? [{ x: Math.log10(bandEdge), label: 'edge' }] : []),
];

const written: string[] = [];
const save = (name: string, svg: string) => {
  writeFileSync(`${root}docs/${name}`, svg + '\n');
  written.push(name);
};

// ── Spectra at six rows, voice from the stage ─────────────────────────────
{
  const rows = Object.keys(entry('stepped', 'stage')?.curves ?? {}).map(Number);
  const panels: Panel[] = rows.map((r) => ({
    title: `Row ${r}, ${num(entry('stepped', 'stage')!.rows[r - 1].distance).toFixed(1)} m`,
    xRange: logRange,
    yRange: [-30, 15],
    markers,
    lines: VARIANTS.flatMap((v) => {
      const c = entry(v, 'stage')?.curves[r];
      if (!c) return [];
      const xy = finite(c.f.map((f) => Math.log10(num(f))), c.level.map(num));
      return [{ label: NAME[v], color: COLOR[v], width: v === 'stepped' ? 2 : 1.5, ...xy } as Line];
    }),
  }));
  save(
    'spectra.svg',
    smallMultiples(panels, {
      columns: 3,
      width: 960,
      panelHeight: 210,
      xLabel: 'frequency (Hz)',
      xFormat: hz,
      xTicks: LOG_TICKS,
      title: 'Voice from the orchestra centre: level re free field (dB), 1/6-octave',
    }),
  );
}

// ── Level along the cavea per octave band ────────────────────────────────
{
  const bands = scene.bands.slice(0, 4);
  const panels: Panel[] = bands.map((b, bi) => ({
    title: `${b >= 1000 ? `${b / 1000} k` : b} Hz octave`,
    yRange: [-15, 15],
    lines: VARIANTS.flatMap((v) => {
      const e = entry(v, 'stage');
      if (!e) return [];
      const xy = finite(e.rows.map((r) => r.row), e.rows.map((r) => num(r.bands[bi])));
      return [{ label: NAME[v], color: COLOR[v], width: v === 'stepped' ? 2 : 1.5, ...xy } as Line];
    }),
  }));
  save('rows.svg', smallMultiples(panels, { columns: 2, width: 960, panelHeight: 200, xLabel: 'seat row', xFormat: (v) => v.toFixed(0), title: 'Voice from the orchestra centre: level re free field by row (dB)' }));
}

// ── What the steps do: stepped − smooth, voice and crowd ─────────────────
{
  const diff = (path: 'stage' | 'noise', r: number) => {
    const a = entry('stepped', path)?.rows[r - 1];
    const b = entry('smooth', path)?.rows[r - 1];
    return a && b ? scene.bands.map((_, k) => num(a.bands[k]) - num(b.bands[k])) : null;
  };
  const panels: Panel[] = (['stage', 'noise'] as const).filter((p) => entry('stepped', p) && entry('smooth', p)).map((path) => {
    const e = entry('stepped', path)!;
    return {
      title: path === 'stage' ? 'Voice from the orchestra' : `Crowd noise from row ${scene.noiseRow}`,
      yRange: [-25, 10] as [number, number],
      lines: scene.bands.slice(0, 4).map((b, bi) => ({
        label: `${b} Hz`,
        color: PALETTE.series[bi] ?? PALETTE.neutral,
        ...finite(e.rows.map((r) => r.row), e.rows.map((r) => diff(path, r.row)?.[bi] ?? NaN)),
      })),
    };
  });
  if (panels.length) save('steps.svg', smallMultiples(panels, { columns: 2, width: 960, panelHeight: 220, xLabel: 'seat row', xFormat: (v) => v.toFixed(0), title: 'Stepped minus smooth, per octave band (dB)' }));
}

// ── Bloch dispersion ─────────────────────────────────────────────────────
if (data.bloch) {
  const b = data.bloch;
  const dd = b.period;
  const strong = b.points.filter((p) => num(p.strength) > -20);
  const lines: Line[] = foldedSoundLine(dd, 1000).map((l, i) => ({
    label: i === 0 ? 'sound line, folded' : '',
    color: PALETTE.neutral,
    dashed: true,
    width: 1,
    x: l.k.map((k) => (k * dd) / Math.PI),
    y: l.f,
  }));
  lines.unshift({ label: 'FDTD modes', color: PALETTE.series[1], dots: true, x: strong.map((p) => (num(p.k) * dd) / Math.PI), y: strong.map((p) => num(p.f)) });
  save(
    'dispersion.svg',
    smallMultiples([{ title: `One row, ${b.shape.riser.toFixed(2)} × ${b.shape.tread.toFixed(2)} m, period ${dd.toFixed(3)} m`, lines, yRange: [0, 700], xRange: [0, 1] }], {
      columns: 1,
      width: 640,
      panelHeight: 300,
      xLabel: 'Bloch wavenumber along the slope, k d / π',
      xFormat: (v) => v.toFixed(1),
      title: 'Waves guided by the seat rows (Hz)',
    }),
  );
}

// ── Strip transmission ───────────────────────────────────────────────────
if (data.strip) {
  const s = data.strip;
  const m = gratingMarks(shape, s.theta);
  const xy = finite(s.f.map((f) => Math.log10(num(f))), s.stepped.map((v, k) => num(v) - num(s.smooth[k])));
  save(
    'strip.svg',
    smallMultiples(
      [
        {
          title: `24 rows, plane wave at ${s.theta}° to the slope, last 8 rows`,
          xRange: logRange,
          yRange: [-25, 15],
          markers: [
            { x: Math.log10(m.backwardOnset), label: 'c/d(1+cos θ)' },
            { x: Math.log10(m.quarterWave), label: 'c/4h' },
            ...(bandEdge ? [{ x: Math.log10(bandEdge), label: 'edge' }] : []),
          ],
          lines: [{ label: 'stepped − smooth', color: PALETTE.series[1], ...xy }],
        },
      ],
      { columns: 1, width: 640, panelHeight: 260, xLabel: 'frequency (Hz)', xFormat: hz, xTicks: LOG_TICKS, title: 'A flight of rows: transmission, stepped minus smooth (dB)' },
    ),
  );
}

// ── Tables ───────────────────────────────────────────────────────────────
const md: string[] = [];
const f1 = (v: number) => (Number.isFinite(v) ? (v > 0 ? '+' : '') + v.toFixed(1) : '–');
const tableRows = [5, 15, 25, 34, 45, 55].filter((r) => r <= scene.rows);
const bands = scene.bands.filter((b) => b * Math.SQRT2 <= scene.fMax);
md.push(`Scene: ${scene.dims} dimensions, Δx = ${scene.dx * 100} cm (resolved to ${(scene.fMax / 1000).toFixed(1)} kHz), voice at the ${scene.source === 'centre' ? 'orchestra centre' : scene.source}, crowd noise at row ${scene.noiseRow}.`, '');
md.push('### Voice from the orchestra: level re free field (dB)', '');
md.push(`| Row | Distance | ${bands.map((b) => `${b} Hz: stepped / smooth / audience`).join(' | ')} | C50 stepped / smooth |`);
md.push(`| --- | --- | ${bands.map(() => '---').join(' | ')} | --- |`);
for (const r of tableRows) {
  const e = (v: Variant) => entry(v, 'stage')?.rows[r - 1];
  const cells = bands.map((_, bi) => VARIANTS.map((v) => f1(num(e(v)?.bands[bi]))).join(' / '));
  md.push(`| ${r} | ${num(e('stepped')?.distance).toFixed(1)} m | ${cells.join(' | ')} | ${num(e('stepped')?.c50).toFixed(0)} / ${num(e('smooth')?.c50).toFixed(0)} dB |`);
}
md.push('');
const mean = (path: 'stage' | 'noise', bi: number, from = 1, to = scene.rows, skip?: number) => {
  const a = entry('stepped', path);
  const b = entry('smooth', path);
  if (!a || !b) return NaN;
  const vals: number[] = [];
  for (let r = from; r <= to; r++) {
    if (skip !== undefined && Math.abs(r - skip) < 3) continue;
    const v = num(a.rows[r - 1].bands[bi]) - num(b.rows[r - 1].bands[bi]);
    if (Number.isFinite(v)) vals.push(v);
  }
  return vals.reduce((s, v) => s + v, 0) / Math.max(vals.length, 1);
};
md.push('### Stepped minus smooth, mean over all rows (dB)', '');
md.push(`| Path | ${bands.map((b) => `${b} Hz`).join(' | ')} |`);
md.push(`| --- | ${bands.map(() => '---').join(' | ')} |`);
md.push(`| Voice from the orchestra | ${bands.map((_, bi) => f1(mean('stage', bi))).join(' | ')} |`);
if (entry('stepped', 'noise')) md.push(`| Crowd noise from row ${scene.noiseRow} (rows within 2 of it excluded) | ${bands.map((_, bi) => f1(mean('noise', bi, 1, scene.rows, scene.noiseRow))).join(' | ')} |`);
md.push('');
if (bandEdge) md.push(`Bloch band edge of the guided wave: ${bandEdge.toFixed(0)} Hz (c/2d = ${(C0 / (2 * d)).toFixed(0)} Hz, c/4h = ${(C0 / (4 * shape.riser)).toFixed(0)} Hz).`, '');
writeFileSync(`${root}docs/results.md`, md.join('\n') + '\n');
written.push('results.md');
console.log(`wrote ${written.map((w) => `docs/${w}`).join(', ')}`);
