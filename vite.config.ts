import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { defineConfig } from 'vite';

const modelsDir = new URL('./public/models/', import.meta.url);
const models = existsSync(modelsDir)
  ? readdirSync(modelsDir, { withFileTypes: true })
      .filter(entry => (entry.isFile() || entry.isSymbolicLink()) && entry.name.endsWith('.gguf'))
      .map(entry => entry.name)
  : [];
const manifest = new URL('default.json', modelsDir);
let modelConfig = existsSync(manifest) ? JSON.parse(readFileSync(manifest, 'utf8')) : null;
if (models.length === 1) {
  const model = models[0], head = model.replace(/\.gguf$/, '.head.json');
  if (!existsSync(new URL(encodeURIComponent(head), modelsDir))) throw new Error(`Missing public/models/${head}`);
  const matching = modelConfig?.model === model;
  modelConfig = {
    label: matching ? modelConfig.label : model.replace(/\.gguf$/, ''),
    model: encodeURIComponent(model),
    head: encodeURIComponent(head),
    version: String(statSync(new URL(encodeURIComponent(model), modelsDir)).mtimeMs),
    autoload: matching && modelConfig.autoload === true,
  };
}

const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  base: './',
  define: { __BUNDLED_MODEL_CONFIG__: JSON.stringify(modelConfig) },
  server: { headers },
  preview: { headers },
  optimizeDeps: { exclude: ['@wllama/wllama'] },
  build: { assetsInlineLimit: 0 },
});
