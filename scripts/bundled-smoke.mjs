import { chromium } from 'playwright';
import { preview } from 'vite';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';

// Run after prepare-model and build. Always close the temporary test server.
const config = JSON.parse(await fs.readFile('dist/models/default.json', 'utf8'));
const server = await preview({ preview: { host: '127.0.0.1', port: 4174, strictPort: true } });
let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM ?? '/usr/bin/chromium', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let autoload = false;
  await page.route('**/models/default.json', route => route.fulfill({
    json: { ...config, autoload },
  }));
  const waitReady = async () => {
    await page.waitForFunction(() => document.querySelector('#model-status').textContent.includes('ready') ||
      !document.querySelector('#error').hidden, null, { timeout: 180000 });
    assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
    assert.match(await page.locator('#model-status').textContent(), /ready/);
  };
  const score = async () => {
    await page.locator('#text').fill('The rain stopped just before we reached the station. I left my umbrella on the train anyway.');
    await page.locator('#analyze').click();
    await page.waitForFunction(() => !document.querySelector('#result').hidden || !document.querySelector('#error').hidden);
    assert.equal(await page.locator('#error').isVisible(), false, await page.locator('#error').textContent());
    return page.locator('#score').textContent();
  };

  await page.goto('http://127.0.0.1:4174');
  await page.waitForFunction(() => !document.querySelector('#load-bundled').disabled);
  assert.equal(await page.locator('#model-status').textContent(), 'No model loaded');
  await page.locator('#load-bundled').click();
  await waitReady();
  const firstScore = await score();
  assert.equal(await page.locator('input[type="file"]').count(), 0);
  await fs.mkdir('test-results', { recursive: true });
  await page.screenshot({ path: 'test-results/bundled.png', fullPage: true });
  console.log(`PASS: one-click URL loading and inference (${firstScore}) with no file selection`);

  autoload = true;
  await page.reload();
  await waitReady();
  assert.equal(await score(), firstScore);
  console.log('PASS: automatic loading on page open, same score');

  autoload = false;
  await page.reload();
  await page.route(`**/${config.head}`, route => route.fulfill({ status: 404, body: 'Missing head' }));
  await page.locator('#load-bundled').click();
  await page.waitForFunction(() => !document.querySelector('#error').hidden);
  assert.match(await page.locator('#error').textContent(), /HTTP 404/);
  assert.equal(await page.locator('#analyze').isDisabled(), true);
  assert.equal(await page.locator('#load-bundled').isDisabled(), false);
  await page.unroute(`**/${config.head}`);
  await page.locator('#load-bundled').click();
  await waitReady();
  assert.equal(await score(), firstScore);
  assert.deepEqual(errors, []);
  console.log('PASS: missing-file recovery by retrying bundled loading');
} finally {
  await browser?.close();
  await server.close();
  console.log('Temporary test server stopped');
}
