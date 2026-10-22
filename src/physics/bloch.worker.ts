// Runs the Bloch-cell dispersion sweep off the main thread.
import { blochBands, type BlochOptions } from './rows.ts';

self.onmessage = (e: MessageEvent<{ options: BlochOptions; count: number }>) => {
  const { options, count } = e.data;
  const bands = blochBands(options, count, (done) => self.postMessage({ progress: done }));
  self.postMessage({ bands });
};
