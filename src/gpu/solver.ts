// WebGPU side of the solver: buffers, the three compute pipelines and the step
// loop, plus readback of the probe recording. Mirrors CpuFdtd in
// src/physics/fdtd.ts, which the tests run.
import fdtdSource from '../shaders/fdtd.wgsl?raw';
import {
  C0,
  COURANT,
  RHO0,
  packMaterials,
  pmlProfile,
  timeStep,
  type GridSpec,
  type SourceSpec,
} from '../physics/fdtd.ts';
import type { Runner } from '../physics/cases.ts';

const PARAM_BYTES = 48;
const usage = GPUBufferUsage;
// Rough cell updates per submit, so a long run neither stalls the page nor
// trips the GPU watchdog.
const UPDATES_PER_SUBMIT = 3e8;

export class GpuFdtd {
  readonly device: GPUDevice;
  readonly nx: number;
  readonly ny: number;
  readonly n: number;
  readonly dx: number;
  readonly dt: number;
  readonly pressure: GPUBuffer; // vec2f per cell, px + py is the pressure
  readonly cells: GPUBuffer;
  steps = 0;

  private readonly spec: GridSpec;
  private readonly params: GPUBuffer;
  private readonly materials: GPUBuffer;
  private readonly velocity: GPUBuffer;
  private readonly displacement: GPUBuffer;
  private readonly sigma: GPUBuffer;
  private signal: GPUBuffer;
  private signalLength = 0;
  private meta: GPUBuffer; // step counter, then probe cells
  // Material ids and source weights, interleaved as the shader reads them.
  private readonly cellData: Uint32Array;
  private record: GPUBuffer;
  private probeCount = 0;
  private group!: GPUBindGroup;
  private readonly bindLayout: GPUBindGroupLayout;
  private readonly velocityPipeline: GPUComputePipeline;
  private readonly pressurePipeline: GPUComputePipeline;
  private readonly probePipeline: GPUComputePipeline;
  private readonly groups: { x: number; y: number };

  constructor(device: GPUDevice, spec: GridSpec, courant = COURANT) {
    this.device = device;
    this.spec = spec;
    this.nx = spec.nx;
    this.ny = spec.ny;
    this.n = spec.nx * spec.ny;
    this.dx = spec.dx;
    this.dt = timeStep(spec.dx, courant);
    const n = this.n;

    const storage = (bytes: number, extra = 0) =>
      device.createBuffer({ size: Math.max(bytes, 16), usage: usage.STORAGE | usage.COPY_DST | usage.COPY_SRC | extra });
    this.pressure = storage(8 * n);
    this.velocity = storage(8 * n);
    this.displacement = storage(8 * n);
    this.cells = storage(8 * n);
    this.cellData = new Uint32Array(2 * n);
    this.sigma = storage(8 * (spec.nx + spec.ny));
    this.signal = storage(4);
    this.meta = storage(4);
    this.record = storage(4);
    this.params = device.createBuffer({ size: PARAM_BYTES, usage: usage.UNIFORM | usage.COPY_DST });
    this.materials = device.createBuffer({ size: 128, usage: usage.UNIFORM | usage.COPY_DST });

    // One explicit layout shared by all three entry points, so one bind group serves them.
    const entry = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    });
    const types: GPUBufferBindingType[] = [
      'uniform',
      'uniform',
      'storage',
      'storage',
      'storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
    ];
    this.bindLayout = device.createBindGroupLayout({ entries: types.map((t, b) => entry(b, t)) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindLayout] });
    const module = device.createShaderModule({ code: fdtdSource, label: 'fdtd' });
    const pipeline = (entryPoint: string) =>
      device.createComputePipeline({ layout, compute: { module, entryPoint }, label: entryPoint });
    this.velocityPipeline = pipeline('velocity');
    this.pressurePipeline = pipeline('pressureStep');
    this.probePipeline = pipeline('probe');
    this.groups = { x: Math.ceil(spec.nx / 16), y: Math.ceil(spec.ny / 16) };

    this.writeGrid();
    this.rebind();
  }

  private rebind() {
    const buffers = [
      this.params,
      this.materials,
      this.pressure,
      this.velocity,
      this.displacement,
      this.cells,
      this.sigma,
      this.signal,
      this.meta,
      this.record,
    ];
    this.group = this.device.createBindGroup({
      layout: this.bindLayout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  private writeParams() {
    const data = new ArrayBuffer(PARAM_BYTES);
    const u = new Uint32Array(data);
    const i = new Int32Array(data);
    const f = new Float32Array(data);
    u[0] = this.nx;
    u[1] = this.ny;
    u[2] = this.spec.periodic ? 1 : 0;
    i[3] = this.spec.periodic?.shift ?? 0;
    f[4] = this.dt;
    f[5] = this.dx;
    f[6] = RHO0;
    f[7] = RHO0 * C0 * C0;
    u[8] = this.probeCount;
    u[9] = this.signalLength;
    this.device.queue.writeBuffer(this.params, 0, data);
  }

  // Upload materials, cells and PML profiles from the spec (after editing it in place, call again).
  writeGrid() {
    const { spec, device } = this;
    device.queue.writeBuffer(this.materials, 0, packMaterials(spec.materials, this.dt, spec.dx));
    for (let k = 0; k < this.n; k++) this.cellData[2 * k] = spec.cells[k];
    device.queue.writeBuffer(this.cells, 0, this.cellData);
    const { left, right, bottom, top } = spec.pml;
    const sx = spec.periodic ? pmlProfile(spec.nx, 0, 0, spec.dx) : pmlProfile(spec.nx, left, right, spec.dx);
    const sy = pmlProfile(spec.ny, bottom, top, spec.dx);
    const sigma = new Float32Array(2 * (spec.nx + spec.ny));
    for (let i = 0; i < spec.nx; i++) {
      sigma[2 * i] = sx.centre[i];
      sigma[2 * i + 1] = sx.face[i];
    }
    for (let j = 0; j < spec.ny; j++) {
      sigma[2 * (spec.nx + j)] = sy.centre[j];
      sigma[2 * (spec.nx + j) + 1] = sy.face[j];
    }
    device.queue.writeBuffer(this.sigma, 0, sigma);
    this.writeParams();
  }

  setSource(source: SourceSpec) {
    const bits = new Uint32Array(source.weights.buffer, source.weights.byteOffset, source.weights.length);
    for (let k = 0; k < this.n; k++) this.cellData[2 * k + 1] = bits[k];
    this.device.queue.writeBuffer(this.cells, 0, this.cellData);
    if (this.signal.size < 4 * source.signal.length) {
      this.signal.destroy();
      this.signal = this.device.createBuffer({ size: 4 * source.signal.length, usage: usage.STORAGE | usage.COPY_DST });
      this.rebind();
    }
    if (source.signal.length > 0) this.device.queue.writeBuffer(this.signal, 0, source.signal);
    this.signalLength = source.signal.length;
    this.writeParams();
  }

  // Probe cells and how many steps of recording to keep (older steps are not overwritten).
  setProbes(cells: number[], capacity: number) {
    this.probeCount = cells.length;
    const metaBytes = Math.max(4 * (cells.length + 1), 16);
    if (this.meta.size < metaBytes) {
      this.meta.destroy();
      this.meta = this.device.createBuffer({ size: metaBytes, usage: usage.STORAGE | usage.COPY_DST });
    }
    this.device.queue.writeBuffer(this.meta, 0, Uint32Array.from([0, ...cells]));
    const recordBytes = Math.max(4 * cells.length * capacity, 16);
    const limit = this.device.limits.maxStorageBufferBindingSize;
    if (recordBytes > limit) throw new Error(`recording needs ${recordBytes} bytes, the GPU allows ${limit}`);
    if (this.record.size !== recordBytes) {
      this.record.destroy();
      this.record = this.device.createBuffer({ size: recordBytes, usage: usage.STORAGE | usage.COPY_SRC | usage.COPY_DST });
    }
    this.rebind();
    this.writeParams();
  }

  // Zero the fields and the step counter.
  reset(encoder?: GPUCommandEncoder) {
    const own = !encoder;
    const enc = encoder ?? this.device.createCommandEncoder();
    for (const b of [this.pressure, this.velocity, this.displacement, this.record]) enc.clearBuffer(b);
    enc.clearBuffer(this.meta, 0, 4);
    if (own) this.device.queue.submit([enc.finish()]);
    this.steps = 0;
  }

  encode(encoder: GPUCommandEncoder, steps: number) {
    if (steps <= 0) return;
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.group);
    for (let s = 0; s < steps; s++) {
      pass.setPipeline(this.velocityPipeline);
      pass.dispatchWorkgroups(this.groups.x, this.groups.y);
      pass.setPipeline(this.pressurePipeline);
      pass.dispatchWorkgroups(this.groups.x, this.groups.y);
      pass.setPipeline(this.probePipeline);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
    this.steps += steps;
  }

  // Run from rest for `steps` steps and return the recording, out[n·probes + q].
  async run(steps: number, onProgress?: (done: number) => void, signal?: AbortSignal) {
    this.reset();
    const chunk = Math.min(Math.max(1, Math.floor(UPDATES_PER_SUBMIT / this.n)), 1024);
    for (let done = 0; done < steps; ) {
      if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
      const k = Math.min(chunk, steps - done);
      const enc = this.device.createCommandEncoder();
      this.encode(enc, k);
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      done += k;
      onProgress?.(done);
    }
    return this.readRecord(steps);
  }

  async readRecord(steps: number) {
    const bytes = Math.min(4 * this.probeCount * steps, this.record.size);
    const read = this.device.createBuffer({ size: Math.max(bytes, 16), usage: usage.MAP_READ | usage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.record, 0, read, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(read.getMappedRange(0, bytes).slice(0));
    read.unmap();
    read.destroy();
    return out;
  }

  destroy() {
    for (const b of [
      this.pressure,
      this.velocity,
      this.displacement,
      this.cells,
      this.sigma,
      this.signal,
      this.meta,
      this.record,
      this.params,
      this.materials,
    ]) {
      b.destroy();
    }
  }
}

// Runner for the validation cases: a fresh solver per run.
export const gpuRunner = (device: GPUDevice, onProgress?: (fraction: number) => void): Runner => ({
  async run(grid, source, probes, steps) {
    const sim = new GpuFdtd(device, grid);
    try {
      sim.setSource(source);
      sim.setProbes(probes, steps);
      return await sim.run(steps, (done) => onProgress?.(done / steps));
    } finally {
      sim.destroy();
    }
  },
});
