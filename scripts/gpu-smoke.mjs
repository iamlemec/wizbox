import { chromium } from 'playwright';
import { createServer } from 'vite';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';

// Dedicated temporary server; no user's browser profile or flags are changed.
const server = await createServer({ server: { host: '127.0.0.1', port: 4175, strictPort: true } });
let browser;
try {
  await server.listen();
  const flags = ['--no-sandbox', '--disable-dev-shm-usage', '--enable-gpu', '--enable-unsafe-webgpu',
    '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=vulkan', '--disable-vulkan-surface'];
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM ?? '/usr/bin/chromium', headless: true, args: flags });
  const diagnostics = await browser.newBrowserCDPSession();
  // Initialize Chromium's graphics process before the first headless adapter request.
  await diagnostics.send('SystemInfo.getInfo');
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', msg => { if (msg.type() === 'error') console.error(msg.text().slice(0, 600)); });
  await page.goto('http://127.0.0.1:4175');
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter();
    return a && { vendor: a.info.vendor, architecture: a.info.architecture, fallback: a.info.isFallbackAdapter };
  });
  assert.ok(adapter && !adapter.fallback, 'A hardware WebGPU adapter is required for this test.');
  console.log('Hardware WebGPU adapter:', adapter);
  assert.equal(await page.locator('#execution-mode').inputValue(), 'auto');
  await page.locator('#load-bundled').click();
  await page.waitForFunction(() => document.querySelector('#model-status').textContent.includes('ready') || !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
  assert.match(await page.locator('#model-status').textContent(), /GPU \(WebGPU\)/);
  await page.locator('#text').fill('The rain stopped just before we reached the station. I left my umbrella on the train anyway.');
  await page.locator('#analyze').click();
  await page.waitForFunction(() => !document.querySelector('#result').hidden || !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
  console.log('PASS: automatic GPU selection in the UI, score:', await page.locator('#score').textContent());
  await page.locator('#unload').click();
  await page.waitForFunction(() => document.querySelector('#model-status').textContent === 'No model loaded');

  const reference = JSON.parse(await fs.readFile(process.env.REFERENCE ?? 'test-results/reference.json', 'utf8'));
  const config = JSON.parse(await fs.readFile('public/models/default.json', 'utf8'));
  const head = JSON.parse(await fs.readFile(`public/models/${config.head}`, 'utf8'));
  assert.equal(reference.checkpoint, head.provenance.checkpoint, 'Reference scores must match the bundled checkpoint.');
  await page.evaluate(async config => {
    const { DetectorEngine } = await import('/src/engine.ts');
    window.gpuEngine = new DetectorEngine();
    window.modelUrl = new URL(`/models/${config.model}`, location.href).href;
    window.headUrl = new URL(`/models/${config.head}`, location.href).href;
  }, config);
  const report = [];
  for (const mode of ['auto', 'cpu']) {
    const info = await page.evaluate(async mode => window.gpuEngine.loadFromUrl(window.modelUrl, window.headUrl, 4, undefined, mode), mode);
    assert.equal(info.backend, mode === 'auto' ? 'webgpu' : 'cpu');
    assert.equal(info.cpuFallback, false);
    assert.equal(info.cpuReason, mode === 'auto' ? undefined : 'CPU only is selected');
    console.log('Loaded', mode, info);
    for (const [index, sample] of reference.samples.entries()) {
      const result = await page.evaluate(text => window.gpuEngine.score(text), sample.text);
      const error = Math.abs(result.logit - sample.logit);
      // Compare reduced-precision inference to the original FP32 checkpoint.
      // BF16 also rounds the inputs to the CPU backend's dot products.
      const defaultTolerance = head.provenance.outtype === 'bf16'
        ? (mode === 'auto' ? 0.03 : 0.1) : (mode === 'auto' ? 0.02 : 0.01);
      const tolerance = Number(process.env.ATOL ?? defaultTolerance);
      assert.ok(error <= tolerance, `${mode} sample ${index}: logit error ${error}`);
      const expectedProbability = 1 / (1 + Math.exp(-sample.logit));
      const probabilityError = Math.abs(result.p - expectedProbability);
      assert.ok(probabilityError <= 0.005, `${mode} sample ${index}: probability error ${probabilityError}`);
      for (const [name, threshold] of Object.entries(head.metadata.thresholds ?? {})) {
        assert.equal(result.p >= threshold, expectedProbability >= threshold, `${mode} sample ${index}: ${name} decision differs`);
      }
      report.push({ mode, index, pytorch: sample.logit, actual: result.logit, error, probabilityError });
      console.log(`${mode} sample ${index}: logit error ${error.toFixed(6)}`);
    }
    await page.evaluate(() => window.gpuEngine.unload());
  }

  // An exposed API with no adapter must still choose CPU and produce a score.
  await page.evaluate(() => {
    window.originalGpu = navigator.gpu;
    Object.defineProperty(navigator, 'gpu', { configurable: true, value: { requestAdapter: async () => null } });
  });
  const missingAdapter = await page.evaluate(() => window.gpuEngine.loadFromUrl(window.modelUrl, window.headUrl, 4));
  assert.equal(missingAdapter.backend, 'cpu');
  assert.equal(missingAdapter.cpuFallback, false);
  assert.equal(missingAdapter.cpuReason, 'Browser did not provide a WebGPU adapter');
  await page.evaluate(() => window.gpuEngine.score('No adapter fallback check.'));
  await page.evaluate(() => window.gpuEngine.unload());
  console.log('PASS: no-adapter CPU fallback');

  // Simulate one GPU model-load failure, then use the actual CPU runtime.
  // Get the constructor from this engine's own module instance, avoiding mocks
  // of CPU inference or a separate Vite module copy.
  await page.evaluate(async () => {
    Object.defineProperty(navigator, 'gpu', { configurable: true, value: window.originalGpu });
    await window.gpuEngine.loadFromUrl(window.modelUrl, window.headUrl, 4, undefined, 'cpu');
    const prototype = Object.getPrototypeOf(window.gpuEngine.runtime);
    await window.gpuEngine.unload();
    const original = prototype.loadModel;
    window.loadAttempts = [];
    prototype.loadModel = async function(files, options) {
      window.loadAttempts.push(options.n_gpu_layers);
      if (options.n_gpu_layers > 0) throw new Error('Simulated GPU allocation failure');
      return original.call(this, files, options);
    };
    window.restoreLoader = () => { prototype.loadModel = original; };
  });
  const recovered = await page.evaluate(() => window.gpuEngine.loadFromUrl(window.modelUrl, window.headUrl, 4));
  assert.equal(recovered.backend, 'cpu');
  assert.equal(recovered.cpuFallback, true);
  assert.match(recovered.cpuReason, /Simulated GPU allocation failure/);
  assert.deepEqual(await page.evaluate(() => window.loadAttempts), [99999, 0]);
  await page.evaluate(async () => { await window.gpuEngine.score('GPU allocation fallback check.'); await window.gpuEngine.unload(); window.restoreLoader(); });
  console.log('PASS: failed GPU load cleans up and retries real CPU inference');
  assert.deepEqual(errors, []);
  await fs.writeFile('test-results/gpu-parity.json', JSON.stringify({ checkpoint: head.provenance.checkpoint, outtype: head.provenance.outtype, adapter, report }, null, 2) + '\n');
} finally {
  await browser?.close();
  await server.close();
  console.log('Temporary GPU test server stopped');
}
