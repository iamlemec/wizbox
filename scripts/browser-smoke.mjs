import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';

const modelDirectory = `${process.env.UI_ONLY ? 'dist' : 'public'}/models`;
const config = JSON.parse(await fs.readFile(`${modelDirectory}/default.json`, 'utf8'));
const headPath = `${modelDirectory}/${config.head}`;
const head = JSON.parse(await fs.readFile(headPath, 'utf8'));
const reference = JSON.parse(await fs.readFile(process.env.REFERENCE ?? 'test-results/reference.json', 'utf8'));
assert.equal(reference.checkpoint, head.provenance.checkpoint, 'Reference scores must match the bundled checkpoint.');
const url = process.env.APP_URL ?? 'http://127.0.0.1:5173';
const modelUrl = new URL(`models/${config.model}`, url).href;
const headUrl = new URL(`models/${config.head}`, url).href;
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM ?? '/usr/bin/chromium', headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'] });
const page = await browser.newPage({ viewport: { width: 1360, height: 1050 } });
const pageErrors = [], externalRequests = [];
page.on('pageerror', error => pageErrors.push(error.message));
page.on('console', message => { if (message.type() === 'error') console.error(message.text().slice(0, 800)); });
await page.route('**/*', route => {
  if (new URL(route.request().url()).origin !== new URL(url).origin) {
    externalRequests.push(route.request().url());
    return route.abort();
  }
  return route.continue();
});
await page.route('**/models/default.json', route => route.fulfill({ json: { ...config, autoload: false } }));
await fs.mkdir('test-results', { recursive: true });
try {
  await page.goto(url);
  await page.locator('h1').waitFor({ state: 'visible' });
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  await page.screenshot({ path: 'test-results/desktop.png', fullPage: true });
  await page.locator('#load-bundled').click();
  await page.waitForFunction(() => document.querySelector('#model-status').textContent.includes('ready') || !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
  console.log('PASS: model loaded through the interface');
  await page.locator('#text').fill(reference.samples[0].text);
  await page.locator('#analyze').click();
  await page.waitForFunction(() => !document.querySelector('#result').hidden || !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
  const uiScore = parseFloat(await page.locator('#score').textContent()) / 100;
  const refScore = 1 / (1 + Math.exp(-reference.samples[0].logit));
  assert.ok(Math.abs(uiScore - refScore) < 0.003, `${uiScore} != ${refScore}`);
  await page.screenshot({ path: 'test-results/result.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: 'test-results/mobile.png', fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.locator('#text').fill(Array(30).fill(reference.samples[0].text).join(' '));
  await page.locator('#analyze').click();
  await page.waitForFunction(() => !document.querySelector('#result').hidden || !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
  assert.equal(await page.locator('#window-results tr').count(), 2);
  await page.locator('#paper-rule').selectOption('mean');
  assert.match(await page.locator('#result-detail').textContent(), /average of windows/);
  await page.locator('#unload').click();
  await page.waitForFunction(() => document.querySelector('#model-status').textContent === 'No model loaded');

  const report = [];
  if (!process.env.UI_ONLY) {
  // Use the same application engine and bundled model URLs.
  await page.evaluate(async ({ modelUrl, headUrl }) => {
    const { DetectorEngine } = await import('/src/engine.ts');
    window.testEngine = new DetectorEngine();
    await window.testEngine.loadFromUrl(modelUrl, headUrl, 4);
  }, { modelUrl, headUrl });
  for (const [i, sample] of reference.samples.entries()) {
    const actual = await page.evaluate(async text => {
      const score = await window.testEngine.score(text);
      // Inspect the stock tokenizer as well as final scores; no inference mocks.
      const { normalizeText, truncateTokens } = await import('/src/detector.ts');
      const e = window.testEngine;
      const full = await e.runtime.tokenize(normalizeText(text, e.head.metadata.mask_digits ?? false), { addSpecial: true, parseSpecial: true });
      return { ...score, ids: truncateTokens(full, e.head.metadata.max_length ?? 512, e.head.special_tokens.sep) };
    }, sample.text);
    assert.deepEqual(actual.ids, sample.tokens, `token mismatch: sample ${i}`);
    const error = Math.abs(actual.logit - sample.logit);
    report.push({ sample: i, tokens: actual.tokens, pytorch: sample.logit, browser: actual.logit, error });
    console.log(`Sample ${i}: ${actual.tokens} tokens, logit error ${error.toFixed(6)}`);
    assert.ok(error <= Number(process.env.ATOL ?? 0.01), `sample ${i} logit error ${error}`);
  }
  await page.evaluate(async () => window.testEngine.unload());
  }
  // A valid JSON head from a different export must not silently produce scores.
  const mismatched = JSON.parse(await fs.readFile(headPath, 'utf8'));
  mismatched.bias += 0.001;
  await page.route(`**/${config.head}`, route => route.fulfill({ json: mismatched }));
  await page.locator('#load-bundled').click();
  await page.waitForFunction(() => !document.querySelector('#error').hidden, null, { timeout: 180000 });
  assert.match(await page.locator('#error').textContent(), /do not match/);
  assert.equal(await page.locator('#analyze').isDisabled(), true);
  assert.deepEqual(pageErrors, []);
  assert.deepEqual(externalRequests, [], 'the runtime should not need CDN assets');
  if (report.length) await fs.writeFile(process.env.REPORT ?? 'test-results/browser-parity.json', JSON.stringify(report, null, 2) + '\n');
  console.log(`PASS: UI, mobile layout, ${report.length} tokenizer/logit comparisons, mismatched files, no external requests`);
} finally { await browser.close(); }
