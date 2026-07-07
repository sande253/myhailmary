import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  root: '.',
  base: './',
  server: {
    // Port is overridden by launch_viewer.sh via --port flag.
    port: 8080,
    open: false,
    // Allow serving .ply files from anywhere in the project tree
    // when loaded via the file-picker (CORS not an issue for local use).
    fs: {
      allow: ['..'],
    },
  },
  build: {
    outDir: 'dist',
    rollupOptions: {
      input: resolve(__dirname, 'index.html'),
    },
  },
  optimizeDeps: {
    // GaussianSplats3D ships as ESM; Vite handles it correctly.
    include: ['three', '@mkkellogg/gaussian-splats-3d'],
  },
});

