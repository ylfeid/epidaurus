// Draws the running solver's pressure field into the viewport canvas.
import renderSource from '../shaders/render.wgsl?raw';
import { diverging, wgslColormap } from '../ui/colormaps.ts';
import type { GpuFdtd } from './solver.ts';

export interface ViewRect {
  x0: number; // cells, bottom-left
  y0: number;
  w: number;
  h: number;
}

export class Renderer {
  readonly context: GPUCanvasContext;
  private readonly device: GPUDevice;
  private readonly pipeline: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  private group: GPUBindGroup | null = null;
  private sim: GpuFdtd | null = null;

  constructor(device: GPUDevice, canvas: HTMLCanvasElement) {
    this.device = device;
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.context = canvas.getContext('webgpu')!;
    this.context.configure({ device, format, alphaMode: 'opaque' });
    const module = device.createShaderModule({ code: [wgslColormap('diverging', diverging), renderSource].join('\n'), label: 'render' });
    this.pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  attach(sim: GpuFdtd) {
    this.sim = sim;
    this.group = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniform } },
        { binding: 1, resource: { buffer: sim.pressure } },
        { binding: 2, resource: { buffer: sim.cells } },
      ],
    });
  }

  encode(encoder: GPUCommandEncoder, view: ViewRect, gain: number, pml: number) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.075, g: 0.075, b: 0.075, a: 1 },
        },
      ],
    });
    if (this.sim && this.group) {
      this.device.queue.writeBuffer(
        this.uniform,
        0,
        new Float32Array([this.sim.nx, this.sim.ny, view.x0, view.y0, view.w, view.h, gain, pml]),
      );
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.group);
      pass.draw(3);
    }
    pass.end();
  }
}
