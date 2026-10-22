import { resolve } from 'node:path';
import { defineConfig } from 'vite';

// Relative base so the build works under a GitHub Pages subpath. Two pages:
// the lab and the validation suite.
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, 'index.html'),
        validation: resolve(import.meta.dirname, 'validation.html'),
      },
    },
  },
});
