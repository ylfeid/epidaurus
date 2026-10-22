// Epidaurus: app wiring. The physics lives in src/physics, the solver and
// renderer in src/gpu, the sound in src/audio; this file connects them to the page.
import { GpuFdtd, gpuRunner } from './gpu/solver.ts';
import { Renderer, type ViewRect } from './gpu/renderer.ts';
import { Chart, formatHz, type Marker, type Series } from './ui/charts.ts';
import { Auralizer } from './audio/auralizer.ts';
import { C0, maxFrequency, timeStep } from './physics/fdtd.ts';
import { gaussianPulse, lineSourcePressure } from './physics/analytic.ts';
import { energyTime, levelReFreeField, listeningResponse, resample } from './physics/acoustics.ts';
import {
  OCTAVE_BANDS,
  analyseRow,
  grazingAngle,
  prepareRun,
  recordingAt,
  type Point,
  type PreparedRun,
  type RowAnalysis,
} from './physics/experiments.ts';
import {
  DIMENSIONS,
  SOURCE_LABEL,
  VARIANTS,
  VARIANT_LABEL,
  distance,
  seat,
  sourcePosition,
  type SourcePreset,
  domain,
  profile,
  type Profile,
  type TheatreOptions,
  type Variant,
} from './physics/theatre.ts';
import { buildStrip, defaultBloch, foldedSoundLine, gratingMarks, period, slopeAngle, type BandPoint } from './physics/rows.ts';
import { summarize } from './analysis/summary.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

type Path = 'stage' | 'noise';
type FilterMode = Path | 'difference';

const COLOR: Record<Variant, string> = { stepped: '--stepped', smooth: '--smooth', audience: '--audience' };
const PATH_LABEL: Record<Path, string> = { stage: 'voice', noise: 'crowd' };
const F_LOW = 63;

const fail = (reason?: string) => {
  $('unsupported').hidden = false;
  if (reason) $('unsupported-reason').textContent = reason;
};

const fmt = (v: number, digits = 1) => (Number.isFinite(v) ? (v > 0 ? '+' : '') + v.toFixed(digits) : '–');

interface Result {
  run: PreparedRun;
  record: Float32Array;
  rows: Map<number, RowAnalysis>;
}

interface Job {
  key: string;
  variant: Variant;
  path: Path;
  state: 'queued' | 'running' | 'done';
  progress: number;
}

const init = async () => {
  if (!navigator.gpu) return fail();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No suitable GPU adapter was found.');
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed') fail(`The GPU device was lost: ${info.message}`);
  });
  const app = new App(device, new Renderer(device, $<HTMLCanvasElement>('field')));
  app.start();
  // Handle for the console and for regenerating the README figures.
  Object.assign(window, { epidaurus: app });
};

class App {
  private readonly device: GPUDevice;
  private readonly renderer: Renderer;
  private readonly overlay = $<HTMLCanvasElement>('overlay');
  private readonly octx: CanvasRenderingContext2D;
  private readonly viewport = $('viewport');
  private readonly charts = {
    filter: new Chart($<HTMLCanvasElement>('chart-filter')),
    rows: new Chart($<HTMLCanvasElement>('chart-rows')),
    ir: new Chart($<HTMLCanvasElement>('chart-ir')),
    bloch: new Chart($<HTMLCanvasElement>('chart-bloch')),
    strip: new Chart($<HTMLCanvasElement>('chart-strip')),
  };

  // Scene
  private options: TheatreOptions = { dims: DIMENSIONS[0], dx: 0.02, proskenion: false, lowerOnly: false };
  private sourcePreset: SourcePreset = 'centre';
  private variant: Variant = 'stepped';
  private row = 25;
  private noiseRow = 12;
  private filterMode: FilterMode = 'stage';
  private band = 250;

  // Runs
  private results = new Map<string, Result>();
  private jobs: Job[] = [];
  private sim: GpuFdtd | null = null;
  private live: { job: Job; run: PreparedRun } | null = null;
  private paused = false;
  private stopRequested = false;
  private stepsPerFrame = 40;
  private gainLog = 0;
  private lastFrame = performance.now();
  private rate = 0;

  // View, in cells
  private view: ViewRect = { x0: 0, y0: 0, w: 1, h: 1 };
  private drag: { x: number; y: number; view: ViewRect; moved: boolean } | null = null;

  // Sound
  private auralizer: Auralizer | null = null;
  private listenVariant: Variant | 'dry' = 'stepped';
  private voiceDb = 0;
  private crowdDb = -12;

  // Seat-row studies
  private bloch: BandPoint[] | null = null;
  private strip: { f: Float64Array; stepped: number[]; smooth: number[]; theta: number } | null = null;
  private theta = 5;

  constructor(device: GPUDevice, renderer: Renderer) {
    this.device = device;
    this.renderer = renderer;
    this.octx = this.overlay.getContext('2d')!;
    this.readUrl();
    this.buildControls();
    this.bindPointer();
    this.bindKeys();
    new ResizeObserver(() => this.resize()).observe(this.viewport);
  }

  start() {
    this.layoutChanged();
    this.computeLoop();
    requestAnimationFrame(() => this.drawLoop());
  }

  // ------------------------------------------------------------- keys

  private sceneKey() {
    const o = this.options;
    return `${o.dims.id}|${o.dx}|${o.lowerOnly ? 'lower' : 'full'}|${o.proskenion ? 'p' : '-'}|${this.sourcePreset}`;
  }

  private key(variant: Variant, path: Path) {
    return `${this.sceneKey()}|${variant}|${path === 'noise' ? `noise${this.noiseRow}` : 'stage'}`;
  }

  private result(variant: Variant, path: Path) {
    return this.results.get(this.key(variant, path)) ?? null;
  }

  private rowCount() {
    return this.options.dims.lower.count + (this.options.lowerOnly ? 0 : this.options.dims.upper.count);
  }

  // ------------------------------------------------------------- url

  private readUrl() {
    const q = new URLSearchParams(location.search);
    const v = q.get('variant');
    if (v && (VARIANTS as readonly string[]).includes(v)) this.variant = v as Variant;
    const d = DIMENSIONS.find((x) => x.id === q.get('dims'));
    if (d) this.options.dims = d;
    if (q.get('dx') === '0.01') this.options.dx = 0.01;
    if (q.get('cavea') === 'lower') this.options.lowerOnly = true;
    if (q.get('proskenion') === 'on') this.options.proskenion = true;
    const s = q.get('source');
    if (s === 'centre' || s === 'front' || s === 'logeion') this.sourcePreset = s;
    const r = Number(q.get('row'));
    if (r >= 1 && r <= 55) this.row = r;
    const n = Number(q.get('noise'));
    if (n >= 1 && n <= 55) this.noiseRow = n;
  }

  private writeUrl() {
    const q = new URLSearchParams();
    q.set('variant', this.variant);
    q.set('row', String(this.row));
    q.set('noise', String(this.noiseRow));
    if (this.options.dims.id !== 'rindel') q.set('dims', this.options.dims.id);
    if (this.options.dx !== 0.02) q.set('dx', String(this.options.dx));
    if (this.options.lowerOnly) q.set('cavea', 'lower');
    if (this.options.proskenion) q.set('proskenion', 'on');
    if (this.sourcePreset !== 'centre') q.set('source', this.sourcePreset);
    history.replaceState(null, '', `?${q}`);
  }

  // ------------------------------------------------------------- controls

  private toggle<T extends string>(id: string, values: [T, string][], current: () => T, set: (v: T) => void) {
    const el = $(id);
    if (values.length) {
      el.replaceChildren(
        ...values.map(([v, label]) => {
          const b = document.createElement('button');
          b.dataset.value = v;
          b.textContent = label;
          return b;
        }),
      );
    }
    const sync = () => el.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.value === current()));
    el.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button');
      if (!b?.dataset.value) return;
      set(b.dataset.value as T);
      sync();
    });
    sync();
    return sync;
  }

  private syncs: (() => void)[] = [];

  private buildControls() {
    const t = this.toggle.bind(this);
    this.syncs.push(
      t('variants', VARIANTS.map((v) => [v, VARIANT_LABEL[v]]), () => this.variant, (v) => this.setVariant(v)),
      t('dims', DIMENSIONS.map((d) => [d.id, d.label]), () => this.options.dims.id, (id) => {
        this.options.dims = DIMENSIONS.find((d) => d.id === id)!;
        this.layoutChanged();
      }),
      t('grid', [], () => String(this.options.dx), (v) => {
        this.options.dx = Number(v);
        this.layoutChanged();
      }),
      t('extent', [], () => (this.options.lowerOnly ? 'lower' : 'full'), (v) => {
        this.options.lowerOnly = v === 'lower';
        this.layoutChanged();
      }),
      t('proskenion', [], () => (this.options.proskenion ? 'on' : 'off'), (v) => {
        this.options.proskenion = v === 'on';
        if (!this.options.proskenion && this.sourcePreset === 'logeion') this.sourcePreset = 'centre';
        this.layoutChanged();
      }),
      t('source', (['centre', 'front', 'logeion'] as SourcePreset[]).map((s) => [s, SOURCE_LABEL[s]]), () => this.sourcePreset, (s) => {
        this.sourcePreset = s;
        if (s === 'logeion') this.options.proskenion = true;
        this.layoutChanged();
      }),
      t('path-mode', [], () => this.filterMode, (m) => {
        this.filterMode = m;
        this.drawFilter();
      }),
      t('band', OCTAVE_BANDS.map((b) => [String(b), `${formatHz(b)} Hz`]), () => String(this.band), (b) => {
        this.band = Number(b);
        this.drawRows();
      }),
      t('listen-variant', [...VARIANTS.map((v): [string, string] => [v, VARIANT_LABEL[v]]), ['dry', 'dry']], () => this.listenVariant, (v) => {
        this.listenVariant = v as Variant | 'dry';
        this.auralizer?.select(v);
        this.drawListenNote();
      }),
    );

    const range = (id: string, out: string, show: (v: number) => string, set: (v: number) => void) => {
      const input = $<HTMLInputElement>(id);
      const update = () => {
        const v = Number(input.value);
        $(out).textContent = show(v);
        set(v);
      };
      input.addEventListener('input', update);
      $(out).textContent = show(Number(input.value));
      return input;
    };
    range('in-speed', 'out-speed', (v) => `${v} steps`, (v) => (this.stepsPerFrame = v));
    range('in-gain', 'out-gain', (v) => fmt(v * 10, 0) + ' dB', (v) => (this.gainLog = v));
    const row = range('in-row', 'out-row', (v) => String(v), (v) => this.setRow(v));
    row.value = String(this.row);
    $('out-row').textContent = String(this.row);
    const noise = range('in-noise', 'out-noise', (v) => String(v), (v) => this.setNoiseRow(v));
    noise.value = String(this.noiseRow);
    $('out-noise').textContent = String(this.noiseRow);
    range('in-voice', 'out-voice', (v) => `${v} dB`, (v) => {
      this.voiceDb = v;
      this.auralizer?.setLevels(this.voiceDb, this.crowdDb);
    });
    range('in-crowd', 'out-crowd', (v) => `${v} dB`, (v) => {
      this.crowdDb = v;
      this.auralizer?.setLevels(this.voiceDb, this.crowdDb);
    });
    range('in-theta', 'out-theta', (v) => `${v}°`, (v) => (this.theta = v));

    $('btn-play').addEventListener('click', () => this.togglePause());
    $('btn-restart').addEventListener('click', () => this.restart());
    $('btn-run-all').addEventListener('click', () => this.computeAll());
    $('btn-stop').addEventListener('click', () => this.stop());
    $('btn-listen').addEventListener('click', () => this.toggleListen());
    $('btn-bloch').addEventListener('click', () => this.computeBloch());
    $('btn-strip').addEventListener('click', () => this.computeStrip());
  }

  private syncControls() {
    for (const s of this.syncs) s();
    const row = $<HTMLInputElement>('in-row');
    const noise = $<HTMLInputElement>('in-noise');
    row.max = noise.max = String(this.rowCount());
    this.row = Math.min(this.row, this.rowCount());
    this.noiseRow = Math.min(this.noiseRow, this.rowCount());
    row.value = String(this.row);
    noise.value = String(this.noiseRow);
    $('out-row').textContent = String(this.row);
    $('out-noise').textContent = String(this.noiseRow);
  }

  private bindKeys() {
    window.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement).closest('input, select, textarea')) return;
      if (e.key === ' ') {
        e.preventDefault();
        this.togglePause();
      } else if (e.key === 'r' || e.key === 'R') this.restart();
      else if (e.key === 'a' || e.key === 'A') this.computeAll();
      else if (e.key === 'l' || e.key === 'L') this.toggleListen();
      else if (e.key >= '1' && e.key <= '3') this.setVariant(VARIANTS[Number(e.key) - 1]);
      else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault();
        this.setRow(this.row + (e.key === 'ArrowUp' ? 1 : -1));
      }
    });
  }

  // ------------------------------------------------------------- scene changes

  private layoutChanged() {
    this.stopAll();
    this.syncControls();
    this.auralizer?.clear();
    const { domain: g, fMax } = this.geom();
    $('s-grid').textContent = `${g.nx} × ${g.ny}`;
    $('s-cells').textContent = `${((g.nx * g.ny) / 1e6).toFixed(2)} M`;
    $('s-dx').textContent = `${this.options.dx * 100} cm`;
    $('s-fmax').textContent = `${(fMax / 1000).toFixed(1)} kHz`;
    // Fit the view to the domain without its absorbing layers.
    const pml = g.pml;
    const w = g.nx - 2 * pml;
    const h = g.ny - pml;
    const aspect = Math.min(Math.max(w / h, 1.8), 3.2);
    this.viewport.style.aspectRatio = String(aspect);
    this.fit = { x0: pml, y0: 0, w, h };
    this.view = this.fitted();
    this.drawSources();
    this.writeUrl();
    this.enqueue(this.variant, 'stage');
    this.drawAll();
  }

  private fit: ViewRect = { x0: 0, y0: 0, w: 1, h: 1 };

  // The domain fitted to the canvas aspect, centred.
  private fitted(): ViewRect {
    const r = this.overlay.getBoundingClientRect();
    const aspect = r.width / Math.max(r.height, 1) || 2.4;
    const f = this.fit;
    if (f.w / f.h > aspect) {
      const h = f.w / aspect;
      return { x0: f.x0, y0: f.y0 - (h - f.h) / 2, w: f.w, h };
    }
    const w = f.h * aspect;
    return { x0: f.x0 - (w - f.w) / 2, y0: f.y0, w, h: f.h };
  }

  private setVariant(v: Variant) {
    this.variant = v;
    this.syncs.forEach((s) => s());
    this.writeUrl();
    if (!this.result(v, 'stage')) this.enqueue(v, 'stage');
    this.drawAll();
  }

  private setRow(r: number) {
    this.row = Math.min(Math.max(Math.round(r), 1), this.rowCount());
    $<HTMLInputElement>('in-row').value = String(this.row);
    $('out-row').textContent = String(this.row);
    this.writeUrl();
    this.updateListening();
    this.drawAll();
  }

  private setNoiseRow(r: number) {
    this.noiseRow = Math.min(Math.max(Math.round(r), 1), this.rowCount());
    $<HTMLInputElement>('in-noise').value = String(this.noiseRow);
    $('out-noise').textContent = String(this.noiseRow);
    this.writeUrl();
    this.updateListening();
    this.drawAll();
  }

  private geomCache: { key: string; profile: Profile; domain: ReturnType<typeof domain>; fMax: number } | null = null;

  // Profile and grid extent of the current scene, without rasterizing it.
  private geom() {
    const key = this.sceneKey();
    if (this.geomCache?.key !== key) {
      const p = profile(this.options);
      this.geomCache = { key, profile: p, domain: domain(this.options, p), fMax: maxFrequency(this.options.dx, 8) };
    }
    return this.geomCache!;
  }

  private sourceFor(path: Path): Point {
    const p = this.geom().profile;
    if (path === 'noise') return seat(p, this.noiseRow);
    return sourcePosition(this.options, p, this.sourcePreset);
  }

  // A run ready for the solver; building the grid is the slow part, so it waits for its turn.
  private prepare(variant: Variant, path: Path): PreparedRun {
    return prepareRun(this.options, variant, this.sourceFor(path));
  }

  // ------------------------------------------------------------- runs

  private enqueue(variant: Variant, path: Path) {
    const key = this.key(variant, path);
    if (this.results.has(key) || this.jobs.some((j) => j.key === key && j.state !== 'done')) return;
    this.jobs.push({ key, variant, path, state: 'queued', progress: 0 });
    this.drawJobs();
  }

  private computeAll() {
    this.stopRequested = false;
    for (const path of ['stage', 'noise'] as Path[]) for (const v of VARIANTS) this.enqueue(v, path);
  }

  private stop() {
    this.stopRequested = true;
    this.jobs = this.jobs.filter((j) => j.state === 'running');
    this.drawJobs();
  }

  private stopAll() {
    this.jobs = [];
    this.live = null;
    this.sim?.destroy();
    this.sim = null;
  }

  private restart() {
    const key = this.key(this.variant, 'stage');
    this.results.delete(key);
    this.jobs = this.jobs.filter((j) => j.state !== 'running');
    this.live = null;
    this.jobs.unshift({ key, variant: this.variant, path: 'stage', state: 'queued', progress: 0 });
    this.paused = false;
    $('btn-play').textContent = 'Pause';
    this.drawJobs();
  }

  private togglePause() {
    this.paused = !this.paused;
    $('btn-play').textContent = this.paused ? 'Play' : 'Pause';
  }

  private startNext() {
    const job = this.jobs.find((j) => j.state === 'queued');
    if (!job) return;
    if (this.stopRequested && this.live === null && job.key !== this.key(this.variant, 'stage')) return;
    job.state = 'running';
    const run = this.prepare(job.variant, job.path);
    this.sim?.destroy();
    const sim = new GpuFdtd(this.device, run.layout.grid);
    sim.setSource(run.source);
    sim.setProbes(run.probes, run.steps);
    sim.reset();
    this.sim = sim;
    this.renderer.attach(sim);
    this.live = { job, run };
    this.drawJobs();
  }

  private async finish(job: Job, run: PreparedRun, sim: GpuFdtd) {
    const record = await sim.readRecord(run.steps);
    this.results.set(job.key, { run, record, rows: new Map() });
    job.state = 'done';
    job.progress = 1;
    this.jobs = this.jobs.filter((j) => j !== job);
    this.live = null;
    this.drawJobs();
    this.updateListening();
    this.drawAll();
  }

  // Steps the running job, paced by the GPU rather than by animation frames
  // (browsers throttle those for hidden pages, and runs should keep going).
  // The run on screen is held to about one chunk per display frame so the
  // wave can be watched; the others go as fast as the GPU allows.
  private async computeLoop() {
    const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
    for (;;) {
      if (!this.live) this.startNext();
      const live = this.live;
      const sim = this.sim;
      if (!live || !sim || this.paused || live.job.state !== 'running') {
        await sleep(30);
        continue;
      }
      const t0 = performance.now();
      const shown = live.job.variant === this.variant && live.job.path === 'stage' && !document.hidden;
      const n = Math.min(live.run.steps - sim.steps, shown ? this.stepsPerFrame : Math.max(this.stepsPerFrame, 400));
      const encoder = this.device.createCommandEncoder();
      sim.encode(encoder, n);
      this.device.queue.submit([encoder.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      if (this.live !== live) continue; // restarted or rebuilt meanwhile
      const ms = performance.now() - t0;
      this.rate = 0.8 * this.rate + 0.2 * ((sim.n * n) / Math.max(ms, 0.1) / 1000);
      live.job.progress = sim.steps / live.run.steps;
      if (sim.steps >= live.run.steps) await this.finish(live.job, live.run, sim);
      else if (shown) await sleep(Math.max(0, 16 - ms));
    }
  }

  private drawLoop() {
    const encoder = this.device.createCommandEncoder();
    this.renderer.encode(encoder, this.view, this.displayGain(), this.live?.run.layout.pml ?? 32);
    this.device.queue.submit([encoder.finish()]);
    this.drawHud();
    this.drawOverlay();
    const now = performance.now();
    if (this.live && now - this.lastFrame > 250) {
      this.lastFrame = now;
      this.drawJobs();
    }
    requestAnimationFrame(() => this.drawLoop());
  }

  // Colour scale: the free-field peak 10 m from the source.
  private gainCache = new Map<number, number>();
  private displayGain() {
    const dx = this.options.dx;
    let g = this.gainCache.get(dx);
    if (g === undefined) {
      const dt = timeStep(dx);
      const pulse = gaussianPulse(maxFrequency(dx, 8));
      let peak = 0;
      const t0 = 10 / C0;
      for (let k = 0; k < 400; k++) {
        const t = t0 + (k / 400) * 4 * pulse.support[1];
        peak = Math.max(peak, Math.abs(lineSourcePressure(pulse.derivative, pulse.support, 10, t, dx, dt, C0, 200)));
      }
      g = 2 / peak;
      this.gainCache.set(dx, g);
    }
    return g * 10 ** this.gainLog;
  }

  // ------------------------------------------------------------- pointer

  private toScreen(x: number, y: number) {
    const o = this.geom().domain.origin;
    const r = this.overlay.getBoundingClientRect();
    const cx = (x - o.x) / this.options.dx;
    const cy = (y - o.y) / this.options.dx;
    return { x: ((cx - this.view.x0) / this.view.w) * r.width, y: r.height - ((cy - this.view.y0) / this.view.h) * r.height };
  }

  private toWorld(px: number, py: number) {
    const o = this.geom().domain.origin;
    const r = this.overlay.getBoundingClientRect();
    const cx = this.view.x0 + (px / r.width) * this.view.w;
    const cy = this.view.y0 + ((r.height - py) / r.height) * this.view.h;
    return { x: o.x + cx * this.options.dx, y: o.y + cy * this.options.dx };
  }

  private nearestRow(x: number) {
    const rows = this.geom().profile.rows;
    let best = 1;
    let d = Infinity;
    for (const r of rows) {
      const m = Math.abs((r.x0 + r.x1) / 2 - x);
      if (m < d) [d, best] = [m, r.n];
    }
    return best;
  }

  private bindPointer() {
    const el = this.overlay;
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      this.drag = { x: e.clientX, y: e.clientY, view: { ...this.view }, moved: false };
    });
    el.addEventListener('pointermove', (e) => {
      if (!this.drag) return;
      const dxp = e.clientX - this.drag.x;
      const dyp = e.clientY - this.drag.y;
      if (Math.hypot(dxp, dyp) > 4) {
        this.drag.moved = true;
        el.classList.add('dragging');
      }
      if (!this.drag.moved) return;
      const r = el.getBoundingClientRect();
      this.view = {
        ...this.drag.view,
        x0: this.drag.view.x0 - (dxp / r.width) * this.drag.view.w,
        y0: this.drag.view.y0 + (dyp / r.height) * this.drag.view.h,
      };
    });
    el.addEventListener('pointerup', (e) => {
      const d = this.drag;
      this.drag = null;
      el.classList.remove('dragging');
      if (!d || d.moved) return;
      const r = el.getBoundingClientRect();
      const w = this.toWorld(e.clientX - r.left, e.clientY - r.top);
      const n = this.nearestRow(w.x);
      if (e.shiftKey) this.setNoiseRow(n);
      else this.setRow(n);
    });
    el.addEventListener('dblclick', () => (this.view = this.fitted()));
    el.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const r = el.getBoundingClientRect();
        const fx = (e.clientX - r.left) / r.width;
        const fy = 1 - (e.clientY - r.top) / r.height;
        const s = Math.exp(e.deltaY * 0.0015);
        const v = this.view;
        const w = Math.min(Math.max(v.w * s, 40), this.fit.w * 1.5);
        const h = (w / v.w) * v.h;
        this.view = { x0: v.x0 + fx * (v.w - w), y0: v.y0 + fy * (v.h - h), w, h };
      },
      { passive: false },
    );
  }

  private resize() {
    const dpr = window.devicePixelRatio || 1;
    for (const c of [$<HTMLCanvasElement>('field'), this.overlay]) {
      const r = c.getBoundingClientRect();
      c.width = Math.max(1, Math.round(r.width * dpr));
      c.height = Math.max(1, Math.round(r.height * dpr));
    }
    this.view = this.fitted();
    for (const c of Object.values(this.charts)) c.redraw();
  }

  // ------------------------------------------------------------- drawing

  private drawHud() {
    const live = this.live;
    const sim = this.sim;
    const t = sim && live ? sim.steps * timeStep(this.options.dx) * 1000 : 0;
    $('hud-time').textContent = `t = ${t.toFixed(1)} ms`;
    $('hud-variant').textContent = live ? `${VARIANT_LABEL[live.job.variant]} · ${PATH_LABEL[live.job.path]}` : VARIANT_LABEL[this.variant];
    $('s-step').textContent = sim ? `${sim.steps}${live ? ` / ${live.run.steps}` : ''}` : '0';
    $('s-rate').textContent = live && !this.paused ? (this.rate).toFixed(0) : '–';
    $('s-state').textContent = this.paused ? 'paused' : live ? `running ${(live.job.progress * 100).toFixed(0)}%` : '';
  }

  private drawOverlay() {
    const c = this.octx;
    const dpr = window.devicePixelRatio || 1;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const r = this.overlay.getBoundingClientRect();
    c.clearRect(0, 0, r.width, r.height);
    const p = this.geom().profile;
    const dot = (pt: Point, color: string, radius: number, ring = false) => {
      const s = this.toScreen(pt.x, pt.y);
      c.beginPath();
      c.arc(s.x, s.y, radius, 0, Math.PI * 2);
      c.fillStyle = color;
      c.fill();
      if (ring) {
        c.beginPath();
        c.arc(s.x, s.y, radius + 4, 0, Math.PI * 2);
        c.strokeStyle = color;
        c.lineWidth = 1;
        c.stroke();
      }
      return s;
    };
    const css = getComputedStyle(document.documentElement);
    dot(this.sourceFor('stage'), '#ffffff', 3.5, true);
    dot(seat(p, this.noiseRow), css.getPropertyValue('--rose').trim(), 3);
    const l = dot(seat(p, this.row), css.getPropertyValue('--accent').trim(), 3.5, true);
    c.font = `11px ${css.getPropertyValue('--mono').trim()}`;
    c.fillStyle = css.getPropertyValue('--accent').trim();
    c.fillText(`row ${this.row}`, l.x + 10, l.y - 8);
    // Row numbers every ten rows, just under the tread.
    c.fillStyle = css.getPropertyValue('--dim').trim();
    for (const row of p.rows) {
      if (row.n % 10 !== 0 && row.n !== 1) continue;
      const s = this.toScreen((row.x0 + row.x1) / 2, row.y);
      c.fillText(String(row.n), s.x - 6, s.y + 14);
    }
  }

  private drawSources() {
    const d = this.options.dims;
    const rows: [string, string, string][] = [
      ['Orchestra radius', `${d.orchestraRadius.value} m`, d.orchestraRadius.source],
      ['Passage to first step', `${d.passage.value} m`, d.passage.source],
      ['Lower cavea', `${d.lower.count} rows, ${d.lower.riser.value.toFixed(3)} × ${d.lower.tread.value} m`, `${d.lower.riser.source}; ${d.lower.tread.source}`],
      ['Diazoma', `${d.diazoma.value} m`, d.diazoma.source],
      ['Upper cavea', `${d.upper.count} rows, ${d.upper.riser.value.toFixed(3)} × ${d.upper.tread.value} m`, d.upper.riser.source],
      ['Proskenion', `${d.proskenionHeight.value} m high, ${d.proskenionDepth.value} m deep`, `${d.proskenionHeight.source}; depth ${d.proskenionDepth.source}`],
      ['Ear, voice height', '0.8 m above the seat, 1.5 m', 'assumed; Lokki et al. 2013 use 1.5 m for the orchestra source'],
      ['Stone, audience absorption', 'octave bands 63 Hz–8 kHz', 'Rindel 2025, Table III'],
    ];
    const t = $('sources');
    t.innerHTML = '<tr><th>Dimension</th><th>Value</th><th>Source</th></tr>';
    for (const [a, b, s] of rows) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td class="label"></td><td></td><td class="label"></td>';
      tr.children[0].textContent = a;
      tr.children[1].textContent = b;
      tr.children[2].textContent = s;
      t.append(tr);
    }
  }

  private drawJobs() {
    const ul = $('jobs');
    const all: { key: string; variant: Variant; path: Path; state: string; progress: number }[] = [];
    for (const path of ['stage', 'noise'] as Path[]) {
      for (const v of VARIANTS) {
        const key = this.key(v, path);
        const job = this.jobs.find((j) => j.key === key);
        const state = this.results.has(key) ? 'done' : job ? job.state : '';
        all.push({ key, variant: v, path, state, progress: job?.progress ?? (state === 'done' ? 1 : 0) });
      }
    }
    ul.replaceChildren(
      ...all.map((j) => {
        const li = document.createElement('li');
        li.innerHTML = `<span class="k"></span><span class="bar"><i></i></span><span class="v"></span>`;
        li.children[0].innerHTML = `<span class="key-${j.variant}">${VARIANT_LABEL[j.variant]}</span> · ${PATH_LABEL[j.path]}`;
        (li.querySelector('.bar i') as HTMLElement).style.width = `${(j.progress * 100).toFixed(0)}%`;
        const v = li.children[2] as HTMLElement;
        v.textContent = j.state || 'not run';
        v.className = `v ${j.state || 'queued'}`;
        return li;
      }),
    );
  }

  private analysis(variant: Variant, path: Path, row = this.row) {
    const r = this.result(variant, path);
    if (!r) return null;
    let a = r.rows.get(row);
    if (!a) {
      a = analyseRow(r.run, r.record, row, F_LOW);
      r.rows.set(row, a);
    }
    return a;
  }

  private drawAll() {
    this.drawFilter();
    this.drawRows();
    this.drawIr();
    this.drawListener();
    this.drawJobs();
    this.drawListenNote();
    this.drawBloch();
    this.drawStrip();
  }

  // Grating frequencies for the direct sound's incidence on the rows below the listener.
  private filterMarkers(path: Path): Marker[] {
    const p = this.geom().profile;
    const lower = this.row <= this.options.dims.lower.count;
    const shape = { riser: lower ? p.riserLower : p.riserUpper, tread: lower ? p.treadLower : p.treadUpper };
    const from = this.sourceFor(path);
    const theta = Math.abs(grazingAngle(from, seat(p, this.row), slopeAngle(shape)));
    const m = gratingMarks(shape, Math.min(theta, 60));
    const out: Marker[] = [
      { x: m.backwardOnset, label: 'c/d(1+cos θ)' },
      { x: m.quarterWave, label: 'c/4h' },
    ];
    const edge = this.blochEdge();
    if (edge) out.push({ x: edge, label: 'band edge' });
    return out;
  }

  private drawFilter() {
    const series: Series[] = [];
    const g = this.geom();
    if (this.filterMode === 'difference') {
      for (const [path, color] of [
        ['stage', '--stepped'],
        ['noise', '--rose'],
      ] as const) {
        const a = this.analysis('stepped', path);
        const b = this.analysis('smooth', path);
        if (a && b) series.push({ label: PATH_LABEL[path], color, x: a.curve.f, y: a.curve.level.map((v, k) => v - b.curve.level[k]) });
      }
    } else {
      for (const v of VARIANTS) {
        const a = this.analysis(v, this.filterMode);
        if (a) series.push({ label: VARIANT_LABEL[v], color: COLOR[v], x: a.curve.f, y: a.curve.level });
      }
    }
    const from = this.sourceFor(this.filterMode === 'noise' ? 'noise' : 'stage');
    const r = distance(from, seat(g.profile, this.row));
    $('filter-sub').textContent =
      this.filterMode === 'difference'
        ? `row ${this.row}`
        : `row ${this.row}, ${r.toFixed(1)} m from the ${this.filterMode === 'stage' ? 'voice' : 'crowd noise at row ' + this.noiseRow}`;
    this.charts.filter.draw({
      series,
      logX: true,
      xRange: [F_LOW, g.fMax],
      xLabel: 'Hz',
      yUnit: ' dB',
      yRange: this.filterMode === 'difference' ? [-25, 15] : [-30, 15],
      markers: this.filterMarkers(this.filterMode === 'noise' ? 'noise' : 'stage'),
      emptyText: 'computing…',
    });
    $('filter-note').textContent =
      this.filterMode === 'difference'
        ? 'Stepped minus smooth: what the steps themselves do, for the voice and for the crowd noise at the same seat.'
        : 'Level relative to free field at the same distance, 1/6-octave smoothed. Dotted: grating frequencies for the direct sound’s grazing angle at this seat, and the Bloch band edge once computed.';
  }

  private drawRows() {
    const series: Series[] = [];
    const bi = OCTAVE_BANDS.indexOf(this.band);
    for (const v of VARIANTS) {
      const r = this.result(v, 'stage');
      if (!r) continue;
      const x: number[] = [];
      const y: number[] = [];
      for (let n = 1; n <= r.run.probes.length; n++) {
        x.push(n);
        y.push(this.analysis(v, 'stage', n)!.bands[bi]);
      }
      series.push({ label: VARIANT_LABEL[v], color: COLOR[v], x, y });
    }
    this.charts.rows.draw({ series, xLabel: 'row', yUnit: ' dB', markers: [{ x: this.row }], emptyText: 'computing…' });
  }

  private drawIr() {
    const series: Series[] = [];
    for (const v of VARIANTS) {
      const r = this.result(v, 'stage');
      if (!r) continue;
      const h = listeningResponse(recordingAt(r.run, r.record, this.row), r.run.fMax);
      const e = energyTime(h, r.run.fs);
      series.push({ label: VARIANT_LABEL[v], color: COLOR[v], x: Array.from(e.t, (t) => t * 1000), y: e.level });
    }
    this.charts.ir.draw({ series, xLabel: 'ms', yRange: [-50, 2], yUnit: ' dB', emptyText: 'computing…' });
  }

  private drawListener() {
    const t = $('listener-table');
    const head = `<tr><th></th>${OCTAVE_BANDS.map((b) => `<th>${formatHz(b)}</th>`).join('')}<th>C50</th></tr>`;
    const rows = VARIANTS.map((v) => {
      const a = this.analysis(v, 'stage');
      const cells = a ? a.bands.map((b) => `<td>${fmt(b)}</td>`).join('') + `<td>${a.c50.toFixed(1)}</td>` : `<td class="dim" colspan="6">not run</td>`;
      return `<tr><td class="key-${v}">${VARIANT_LABEL[v]}</td>${cells}</tr>`;
    });
    t.innerHTML = head + rows.join('');
    const s = seat(this.geom().profile, this.row);
    const r = distance(this.sourceFor('stage'), s);
    $('hud-listener').textContent = `row ${this.row} · ${r.toFixed(1)} m`;
    $('hud-listener-x').textContent = `direct sound ${((r / C0) * 1000).toFixed(0)} ms`;
  }

  // ------------------------------------------------------------- sound

  private async toggleListen() {
    if (!this.auralizer) {
      this.auralizer = new Auralizer();
      this.auralizer.setLevels(this.voiceDb, this.crowdDb);
      this.updateListening();
      this.drawSpectrogram();
    }
    const a = this.auralizer;
    if (a.playing) {
      a.stop();
      $('btn-listen').textContent = 'Play';
    } else {
      a.select(this.listenVariant);
      await a.play();
      $('btn-listen').textContent = 'Stop';
    }
  }

  private updateListening() {
    const a = this.auralizer;
    if (!a) return;
    for (const v of VARIANTS) {
      const stage = this.result(v, 'stage');
      if (!stage) continue;
      const noise = this.result(v, 'noise');
      const ir = (r: Result) => resample(listeningResponse(recordingAt(r.run, r.record, this.row), r.run.fMax), r.run.fs, a.sampleRate);
      a.setResponses(v, { speech: ir(stage), noise: noise ? ir(noise) : null });
    }
    a.select(this.listenVariant);
    this.drawListenNote();
  }

  private drawListenNote() {
    const { fMax } = this.geom();
    const missing = this.listenVariant !== 'dry' && !this.result(this.listenVariant, 'stage');
    const noNoise = this.listenVariant !== 'dry' && !this.result(this.listenVariant, 'noise');
    $('listen-note').textContent = [
      missing ? `${VARIANT_LABEL[this.listenVariant as Variant]} has not been computed yet.` : '',
      noNoise && !missing ? 'Crowd noise not computed for this variant: Compute A/B.' : '',
      `Synthesized voice and crowd. The simulation resolves sound up to ${(fMax / 1000).toFixed(1)} kHz, so the theatre is band-limited there${this.options.dx > 0.01 ? '; the 1 cm grid doubles it' : ''}. Dry is the same mix at 10 m in free field.`,
    ]
      .filter(Boolean)
      .join(' ');
  }

  private drawSpectrogram() {
    const canvas = $<HTMLCanvasElement>('spectrogram');
    const ctx = canvas.getContext('2d')!;
    const a = this.auralizer!;
    const bins = new Float32Array(a.analyser.frequencyBinCount);
    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(canvas.clientWidth * dpr);
      const h = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (a.playing) {
        ctx.drawImage(canvas, -2, 0);
        a.analyser.getFloatFrequencyData(bins);
        const nyq = a.sampleRate / 2;
        // Log frequency axis, 50 Hz to 5 kHz.
        for (let y = 0; y < h; y++) {
          const f = 50 * (5000 / 50) ** (1 - y / h);
          const v = bins[Math.min(bins.length - 1, Math.round((f / nyq) * bins.length))];
          const t = Math.min(Math.max((v + 100) / 70, 0), 1);
          ctx.fillStyle = `rgb(${Math.round(20 + 204 * t)} ${Math.round(20 + 152 * t * t)} ${Math.round(20 + 65 * t * t * t)})`;
          ctx.fillRect(w - 2, y, 2, 1);
        }
      }
      requestAnimationFrame(draw);
    };
    draw();
  }

  // ------------------------------------------------------------- seat rows

  private rowShape() {
    const p = this.geom().profile;
    return { riser: p.riserLower, tread: p.treadLower };
  }

  private blochEdge() {
    if (!this.bloch) return null;
    // The guided band's highest frequency near the zone edge.
    const d = period(this.bloch.length ? this.blochShape! : this.rowShape());
    const edge = this.bloch.filter((b) => b.k * d > 0.85 * Math.PI && b.f < C0 / (2 * d) && b.strength > -3);
    return edge.length ? Math.max(...edge.map((b) => b.f)) : null;
  }

  private blochShape: { riser: number; tread: number } | null = null;

  private computeBloch() {
    const button = $<HTMLButtonElement>('btn-bloch');
    button.disabled = true;
    // The cell uses the exact lower-cavea dimensions on a 2.5 cm grid where they fit, else 1 cm.
    const dims = this.options.dims.lower;
    const exact = [0.025, 0.01].find((dx) => [dims.riser.value, dims.tread.value].every((v) => Math.abs(v / dx - Math.round(v / dx)) < 1e-6)) ?? 0.01;
    const shape = { riser: Math.round(dims.riser.value / exact) * exact, tread: Math.round(dims.tread.value / exact) * exact };
    this.blochShape = shape;
    const options = { ...defaultBloch(shape), dx: exact, steps: exact < 0.02 ? 22000 : 9000 };
    const worker = new Worker(new URL('./physics/bloch.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      if (e.data.progress !== undefined) {
        $('bloch-note').textContent = `computing ${(e.data.progress * 100).toFixed(0)}%…`;
        return;
      }
      this.bloch = e.data.bands;
      worker.terminate();
      button.disabled = false;
      this.drawBloch();
      this.drawFilter();
    };
    worker.postMessage({ options, count: 24 });
  }

  private drawBloch() {
    const shape = this.blochShape ?? this.rowShape();
    const d = period(shape);
    const fMax = 1000;
    const series: Series[] = foldedSoundLine(d, fMax).map((l, i) => ({
      label: i === 0 ? 'sound line, folded' : '',
      color: '--faint',
      x: l.k.map((k) => (k * d) / Math.PI),
      y: l.f,
      dashed: true,
    }));
    if (this.bloch) {
      const strong = this.bloch.filter((b) => b.strength > -12);
      series.push({ label: 'FDTD modes', color: '--stepped', x: strong.map((b) => (b.k * d) / Math.PI), y: strong.map((b) => b.f), line: false });
    }
    this.charts.bloch.draw({ series, xRange: [0, 1], yRange: [0, fMax], xLabel: 'k∥ d / π', yUnit: ' Hz', emptyText: '' });
    const edge = this.blochEdge();
    $('bloch-note').textContent = this.bloch
      ? `Rows ${shape.riser.toFixed(3)} × ${shape.tread.toFixed(3)} m, period d = ${d.toFixed(3)} m along the slope. Points below the folded sound line are waves bound to the steps; the lowest band bends away from the sound line and flattens at ${edge ? edge.toFixed(0) + ' Hz' : '–'}, below c/2d = ${(C0 / (2 * d)).toFixed(0)} Hz. Grazing sound between that edge and the next band cannot travel along the steps as a guided wave.`
      : 'One row with sheared periodic sides and a Bloch phase across the period: the dispersion of waves guided along the staircase, against the empty-lattice sound line. Runs on the CPU in a worker, about 10 s.';
  }

  private async computeStrip() {
    const button = $<HTMLButtonElement>('btn-strip');
    button.disabled = true;
    const shape = this.rowShape();
    const theta = this.theta;
    const rows = 24;
    const out: Record<'stepped' | 'smooth', number[]> = { stepped: [], smooth: [] };
    let f = new Float64Array(0);
    for (const kind of ['stepped', 'smooth'] as const) {
      $('strip-note').textContent = `running ${kind}…`;
      const strip = buildStrip({ shape, dx: this.options.dx, rows, theta, smooth: kind === 'smooth' });
      const record = await gpuRunner(this.device).run(strip.grid, strip.source, strip.probes, strip.steps);
      // Mean level (power) over the last eight rows.
      const acc: ArrayLike<number>[] = [];
      for (let r = rows - 8; r < rows; r++) {
        const data = new Float64Array(strip.steps);
        for (let n = 0; n < strip.steps; n++) data[n] = record[n * rows + r];
        const curve = levelReFreeField({ signal: strip.source.signal, data, fs: strip.fs, dx: strip.grid.dx }, 1, F_LOW, strip.fMax, 160, 6);
        f = curve.f;
        acc.push(curve.level);
      }
      out[kind] = f.length ? Array.from(f, (_, k) => 10 * Math.log10(acc.reduce((s, c) => s + 10 ** (c[k] / 10), 0) / acc.length)) : [];
    }
    this.strip = { f, stepped: out.stepped, smooth: out.smooth, theta };
    button.disabled = false;
    this.drawStrip();
  }

  private drawStrip() {
    const shape = this.rowShape();
    const s = this.strip;
    const m = gratingMarks(shape, s?.theta ?? this.theta);
    const series: Series[] = s ? [{ label: 'stepped − smooth', color: '--stepped', x: s.f, y: s.stepped.map((v, k) => v - s.smooth[k]) }] : [];
    const markers: Marker[] = [
      { x: m.backwardOnset, label: 'c/d(1+cos θ)' },
      { x: m.bragg, label: 'Bragg' },
      { x: m.quarterWave, label: 'c/4h' },
    ];
    const edge = this.blochEdge();
    if (edge) markers.push({ x: edge, label: 'band edge' });
    this.charts.strip.draw({
      series,
      logX: true,
      xRange: [F_LOW, maxFrequency(this.options.dx, 8)],
      yRange: [-25, 15],
      xLabel: 'Hz',
      yUnit: ' dB',
      markers,
      emptyText: '',
    });
    $('strip-note').textContent = s
      ? `24 rows, plane wave at ${s.theta}° to the mean slope, level at ear height averaged over the last 8 rows, stepped minus smooth. Below the backward-order frequency the steps can only guide or reflect; above it they scatter energy back down the slope.`
      : 'A flight of 24 rows under a plane wave arriving along the slope, like sound from the orchestra reaching the cavea. Runs on the GPU, stepped then smooth.';
  }

  // ------------------------------------------------------------- export

  // The field and its markers as one JPEG (the README's hero image). The
  // WebGPU canvas can only be read in the task that rendered it.
  snapshot(quality = 0.9) {
    const field = $<HTMLCanvasElement>('field');
    this.resize(); // the observer doesn't run while the page is hidden
    const encoder = this.device.createCommandEncoder();
    this.renderer.encode(encoder, this.view, this.displayGain(), this.live?.run.layout.pml ?? 32);
    this.device.queue.submit([encoder.finish()]);
    this.drawOverlay();
    const out = document.createElement('canvas');
    out.width = field.width;
    out.height = field.height;
    const ctx = out.getContext('2d')!;
    ctx.drawImage(field, 0, 0);
    ctx.drawImage(this.overlay, 0, 0, out.width, out.height);
    return out.toDataURL('image/jpeg', quality);
  }

  // JSON of every computed result, for scripts/figures.ts (the README).
  exportResults() {
    return summarize({
      options: this.options,
      sourcePreset: this.sourcePreset,
      noiseRow: this.noiseRow,
      analyse: (v, path, row) => this.analysis(v, path, row),
      result: (v, path) => this.result(v, path),
      bloch: this.bloch,
      blochShape: this.blochShape,
      strip: this.strip,
    });
  }
}

init();
