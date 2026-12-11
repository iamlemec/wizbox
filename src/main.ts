import './style.css';
import { aggregate, makeWindows, normalizeText, resolveThreshold, words, type PaperRule, type TextWindow } from './detector';
import { DetectorEngine, type ExecutionMode } from './engine';

interface BundledModel {
  label: string;
  modelUrl: string;
  headUrl: string;
  autoload: boolean;
}

declare const __BUNDLED_MODEL_CONFIG__: {
  label: string; model: string; head: string; version?: string; autoload?: boolean;
} | null;

const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const textInput = get<HTMLTextAreaElement>('text');
const CPU_THREADS = 4;
const executionMode = get<HTMLSelectElement>('execution-mode');
const unload = get<HTMLButtonElement>('unload');
const loadBundled = get<HTMLButtonElement>('load-bundled');
const analyze = get<HTMLButtonElement>('analyze'), clear = get<HTMLButtonElement>('clear');
const operatingPoint = get<HTMLSelectElement>('operating-point'), paperRule = get<HTMLSelectElement>('paper-rule');
const status = get('model-status'), errorBox = get('error'), resultBox = get('result');
const progressArea = get('progress-area'), progress = get<HTMLProgressElement>('progress');
const engine = new DetectorEngine();
let busy = false, dirty = true, cancelled = false;
let bundledModel: BundledModel | null = null;
let results: (TextWindow & { p: number; logit: number; tokens: number; truncated: boolean })[] = [];
let elapsed = 0;
const pct = (value: number) => `${(value * 100).toFixed(2)}%`;
const normalizedInput = () => normalizeText(textInput.value, false, engine.head?.metadata.collapse_whitespace ?? false);

function showError(error: unknown) {
  errorBox.textContent = error instanceof Error ? error.message : String(error);
  errorBox.hidden = false;
}
function resetResult() { results = []; resultBox.hidden = true; errorBox.hidden = true; }
function refresh() {
  const count = words(normalizedInput()).length;
  get('word-count').textContent = `${count.toLocaleString()} words`;
  loadBundled.disabled = busy || !!engine.head || !bundledModel;
  loadBundled.textContent = engine.head ? 'Detector loaded' : 'Load bundled detector';
  executionMode.disabled = busy || !!engine.head;
  analyze.disabled = busy || dirty || !engine.head || !count;
  analyze.textContent = busy && engine.head ? 'Analyzing…' : 'Analyze text';
  unload.hidden = !engine.head;
  for (const control of [operatingPoint, paperRule, textInput, clear, unload]) control.disabled = busy;
}
function renderResult() {
  if (!results.length || !engine.head) return;
  const threshold = resolveThreshold(engine.head, operatingPoint.value);
  const summary = aggregate(results.map(r => r.p), threshold, paperRule.value as PaperRule);
  get('verdict').textContent = summary.verdict === 'AI' ? 'AI writing signal detected' : 'Below the AI threshold';
  get('score').textContent = pct(summary.p);
  get('meter-fill').style.width = `${summary.p * 100}%`;
  get('threshold-marker').style.left = `${threshold * 100}%`;
  const fallback = !Object.hasOwn(engine.head.metadata.thresholds ?? {}, operatingPoint.value);
  get('result-detail').textContent = `${summary.flagged} of ${results.length} ${results.length === 1 ? 'window clears' : 'windows clear'} the ${threshold.toFixed(5)} threshold${fallback ? ' (fallback; not separately calibrated)' : ''}. ${results.length > 1 ? `Document score uses ${paperRule.selectedOptions[0].text.toLowerCase()}. ` : ''}Completed in ${(elapsed / 1000).toFixed(1)}s.`;
  const notes: string[] = [];
  if (words(normalizedInput()).length < 50) notes.push('Short passage: the detector was trained on passages of 50+ words.');
  const truncated = results.filter(r => r.truncated).length;
  if (truncated) notes.push(`${truncated} ${truncated === 1 ? 'window was' : 'windows were'} truncated to ${engine.head.metadata.max_length ?? 512} tokens, including special tokens.`);
  get('result-warning').textContent = notes.join(' ');
  const body = get('window-results');
  body.replaceChildren();
  results.forEach((r, i) => {
    const row = document.createElement('tr');
    for (const value of [i + 1, `${r.start + 1}–${r.end}`, `${r.tokens}${r.truncated ? ' *' : ''}`, pct(r.p), r.p >= threshold ? 'Above' : 'Below']) {
      const cell = document.createElement('td'); cell.textContent = String(value); row.append(cell);
    }
    body.append(row);
  });
  resultBox.hidden = false;
}

async function loadDetector() {
  if (busy || engine.head) return;
  busy = true; dirty = true; resetResult(); refresh();
  status.textContent = 'Loading bundled detector…';
  get('status-dot').classList.add('neutral');
  status.title = '';
  try {
    if (!bundledModel) throw new Error('No bundled model is configured.');
    const info = await engine.loadFromUrl(bundledModel.modelUrl, bundledModel.headUrl, CPU_THREADS, (loaded, total) => {
      status.textContent = total > 0 && loaded >= total ? 'Initializing detector…'
        : `Downloading model${total > 0 ? ` · ${Math.round(loaded / total * 100)}%` : ` · ${(loaded / 1_048_576).toFixed(0)} MB`}`;
    }, executionMode.value as ExecutionMode);
    dirty = false;
    status.textContent = info.backend === 'webgpu' ? 'Detector ready · GPU (WebGPU)'
      : `Detector ready · CPU${info.cpuReason ? ` · ${info.cpuReason}` : ''}`;
    get('status-dot').classList.remove('neutral');
    status.title = `${engine.head!.provenance.checkpoint} · ${engine.head!.provenance.outtype.toUpperCase()} · ${info.threads} CPU threads`;
  } catch (error) {
    status.textContent = 'Could not load detector'; showError(error);
  } finally { busy = false; refresh(); }
}
loadBundled.addEventListener('click', () => void loadDetector());

unload.addEventListener('click', async () => {
  busy = true; resetResult(); refresh();
  try { await engine.unload(); status.textContent = 'No model loaded'; status.title = ''; get('status-dot').classList.add('neutral'); }
  catch (error) { showError(error); }
  finally { busy = false; dirty = true; refresh(); }
});

analyze.addEventListener('click', async () => {
  if (busy || dirty || !engine.head) return;
  busy = true; cancelled = false; resetResult(); refresh();
  const windows = makeWindows(normalizedInput());
  progressArea.hidden = false; progress.max = windows.length; progress.value = 0;
  const start = performance.now();
  try {
    for (const [i, window] of windows.entries()) {
      get('progress-label').textContent = `Scoring window ${i + 1} of ${windows.length}…`;
      const score = await engine.score(window.text);
      if (cancelled) { results = []; break; }
      results.push({ ...window, ...score }); progress.value = i + 1;
    }
    elapsed = performance.now() - start;
    renderResult();
  } catch (error) { results = []; resultBox.hidden = true; showError(error); }
  finally { busy = false; progressArea.hidden = true; refresh(); }
});
get('cancel').addEventListener('click', () => { cancelled = true; get('progress-label').textContent = 'Stopping after this window…'; });
textInput.addEventListener('input', () => { resetResult(); refresh(); });
clear.addEventListener('click', () => { textInput.value = ''; resetResult(); refresh(); textInput.focus(); });
for (const control of [operatingPoint, paperRule]) control.addEventListener('change', () => { refresh(); renderResult(); });
executionMode.addEventListener('change', () => {
  dirty = true; resetResult(); refresh();
  if (engine.head) status.textContent = 'Settings changed · load detector to apply';
});
refresh();

function getBundledModel(): BundledModel | null {
  const config = __BUNDLED_MODEL_CONFIG__;
  if (!config) return null;
  const modelsUrl = new URL(`${import.meta.env.BASE_URL}models/`, document.baseURI);
  if (typeof config?.label !== 'string' || !config.label ||
      typeof config.model !== 'string' || !config.model ||
      typeof config.head !== 'string' || !config.head ||
      (config.version !== undefined && (typeof config.version !== 'string' || !config.version)) ||
      (config.autoload !== undefined && typeof config.autoload !== 'boolean')) {
    throw new Error('Invalid bundled model configuration. Re-export the model with gguf/convert.py.');
  }
  const modelUrl = new URL(config.model, modelsUrl), headUrl = new URL(config.head, modelsUrl);
  if (![modelUrl, headUrl].every(url => ['http:', 'https:'].includes(url.protocol))) {
    throw new Error('Bundled model URLs must use HTTP or HTTPS.');
  }
  if (config.version) modelUrl.searchParams.set('v', config.version);
  return { label: config.label, modelUrl: modelUrl.href, headUrl: headUrl.href, autoload: config.autoload === true };
}

async function initializeBundledModel() {
  try {
    bundledModel = getBundledModel();
    get('bundled-detail').hidden = !!bundledModel;
    get('bundled-detail').textContent = bundledModel ? '' : 'No bundled model. Export one with gguf/convert.py.';
    loadBundled.title = bundledModel?.label ?? '';
    if (bundledModel) {
      refresh();
      if (bundledModel.autoload && !busy && !engine.head) {
        await loadDetector();
      }
    }
  } catch (error) {
    get('bundled-detail').hidden = false;
    get('bundled-detail').textContent = error instanceof Error ? error.message : String(error);
  }
}
void initializeBundledModel();
