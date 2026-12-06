// Validation page: runs every case in src/physics/cases.ts on the GPU solver,
// plus a step-for-step check of the shaders against the CPU reference.
import { CASES, cpuRunner, crossCheck, type CaseResult, type Runner } from './physics/cases.ts';
import { gpuRunner } from './gpu/solver.ts';
import { Chart } from './ui/charts.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const fail = (reason?: string) => {
  $('unsupported').hidden = false;
  if (reason) $('unsupported-reason').textContent = reason;
};

interface Card {
  id: string;
  title: string;
  description: string;
  run: (gpu: Runner, dx: number) => Promise<CaseResult>;
}

const CARDS: Card[] = [
  {
    id: 'cross-check',
    title: 'shaders vs CPU reference',
    description:
      'two small scenes that touch every branch of the update (PML, rigid, impedance and porous cells, the rigid outer wall, ' +
      'the sheared periodic wrap), run by the WGSL kernels and by CpuFdtd in double precision. Δx = 5 cm whatever the setting.',
    run: (gpu) => crossCheck(gpu, cpuRunner),
  },
  ...CASES,
];

const fmt = (v: number) => {
  if (!Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(2);
  return v.toFixed(a < 0.1 ? 4 : a < 10 ? 3 : 1);
};

const buildCard = (card: Card) => {
  const el = document.createElement('section');
  el.className = 'panel half case';
  el.innerHTML = `
    <header><h2></h2><span class="status">queued</span></header>
    <p class="note"></p>
    <div class="scroll"><table class="grid"><tbody></tbody></table></div>
    <div class="plots"></div>`;
  el.querySelector('h2')!.textContent = card.title;
  el.querySelector('.note')!.textContent = card.description;
  $('cases').append(el);
  return {
    el,
    status: el.querySelector<HTMLElement>('.status')!,
    body: el.querySelector('tbody')!,
    plots: el.querySelector<HTMLElement>('.plots')!,
  };
};

const render = (view: ReturnType<typeof buildCard>, result: CaseResult, seconds: number) => {
  view.body.replaceChildren();
  let passed = true;
  for (const m of result.metrics) {
    const ok = m.value <= m.limit;
    passed &&= ok;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td class="label"></td><td></td><td></td><td></td>`;
    const [label, value, limit, verdict] = tr.children;
    label.textContent = m.label;
    value.textContent = `${fmt(m.value)}${m.unit === '%' ? '%' : m.unit ? ' ' + m.unit : ''}`;
    limit.textContent = `≤ ${fmt(m.limit)}`;
    verdict.textContent = ok ? 'pass' : 'fail';
    verdict.className = ok ? 'pass' : 'fail';
    view.body.append(tr);
  }
  view.status.textContent = `${(result.cells / 1e6).toFixed(2)} M cells · ${result.steps} steps · ${seconds.toFixed(1)} s`;
  view.plots.replaceChildren();
  for (const plot of result.plots) {
    const title = document.createElement('p');
    title.className = 'note';
    title.textContent = plot.title;
    const canvas = document.createElement('canvas');
    canvas.className = 'chart';
    view.plots.append(title, canvas);
    new Chart(canvas).draw({ series: plot.curves, xLabel: plot.xLabel, yRange: plot.yRange });
  }
  return passed;
};

const init = async () => {
  if (!navigator.gpu) return fail();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('no suitable GPU adapter was found.');
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed') fail(`the GPU device was lost: ${info.message}`);
  });

  const views = CARDS.map((c) => ({ card: c, view: buildCard(c) }));
  const button = $<HTMLButtonElement>('btn-run');
  const summary = $('summary');
  const params = new URLSearchParams(location.search);
  if (params.has('dx')) $<HTMLSelectElement>('spacing').value = params.get('dx')!;

  const runAll = async () => {
    button.disabled = true;
    const dx = Number($<HTMLSelectElement>('spacing').value);
    let passed = 0;
    let failed = 0;
    for (const { card, view } of views) {
      view.status.textContent = 'running';
      const gpu = gpuRunner(device, (f) => (view.status.textContent = `running ${(100 * f).toFixed(0)}%`));
      const t0 = performance.now();
      try {
        const ok = render(view, await card.run(gpu, dx), (performance.now() - t0) / 1000);
        if (ok) passed++;
        else failed++;
      } catch (err) {
        failed++;
        view.status.textContent = `error: ${(err as Error).message}`;
        console.error(err);
      }
      summary.innerHTML = `<span class="pass">${passed} passed</span> · <span class="${failed ? 'fail' : ''}">${failed} failed</span>`;
    }
    button.disabled = false;
    // Exposed for automated checks.
    Object.assign(window, { epidaurusValidation: { passed, failed, done: true } });
  };
  button.addEventListener('click', runAll);
  if (params.has('run')) runAll();
};

init();
