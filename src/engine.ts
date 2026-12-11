import { Wllama, LoggerWithoutDebug, type LoadModelParams } from '@wllama/wllama';
import wasm from '@wllama/wllama/esm/wasm/wllama.wasm?url';
import compatWasm from '@wllama/wllama-compat/wasm/wllama.wasm?url';
import compatWorker from '@wllama/wllama-compat/wasm/wllama.js?url';
import { classify, normalizeText, parseHead, truncateTokens, type LinearHead } from './detector';

export type ExecutionMode = 'auto' | 'cpu';

interface WebGPUProbe {
  requestAdapter(): Promise<{
    info?: { isFallbackAdapter?: boolean };
    isFallbackAdapter?: boolean;
  } | null>;
}

async function probeWebGPU(): Promise<{ available: boolean; reason?: string }> {
  const gpu = (navigator as Navigator & { gpu?: WebGPUProbe }).gpu;
  if (!gpu) return { available: false, reason: 'WebGPU is unavailable in this browser context' };
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return { available: false, reason: 'Browser did not provide a WebGPU adapter' };
    // Keep software WebGPU adapters on our WASM CPU path.
    if (adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter ?? false) {
      return { available: false, reason: 'Only a software WebGPU adapter is available' };
    }
    return { available: true };
  } catch (error) {
    return { available: false, reason: `WebGPU adapter request failed: ${error instanceof Error ? error.message : String(error)}` };
  }
}

export class DetectorEngine {
  private runtime: Wllama | null = null;
  head: LinearHead | null = null;

  async load(files: File[], headText: string, threads: number, mode: ExecutionMode = 'auto') {
    if (!files.length) throw new Error('Choose the browser GGUF file.');
    return this.loadSource(files, headText, threads, mode);
  }

  async loadFromUrl(modelUrl: string, headUrl: string, threads: number,
                    onProgress?: (loaded: number, total: number) => void, mode: ExecutionMode = 'auto') {
    const response = await fetch(headUrl, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`Could not fetch the classifier (HTTP ${response.status}). Check the bundled model files.`);
    const headText = await response.text();
    if (headText.length > 1_000_000) throw new Error('The classifier JSON should be smaller than 1 MB.');
    return this.loadSource(modelUrl, headText, threads, mode, onProgress);
  }

  private async loadSource(source: File[] | string, headText: string, threads: number, mode: ExecutionMode,
                           onProgress?: (loaded: number, total: number) => void) {
    const head = parseHead(headText);
    await this.unload();
    let gpuLayers = 0;
    let cpuFallback = false;
    let cpuReason: string | undefined;
    const createRuntime = () => {
      gpuLayers = 0;
      const runtime = new Wllama({ default: wasm }, {
        logger: {
          ...LoggerWithoutDebug,
          // v4 has no public backend field. Use its native offload report rather
          // than claiming GPU usage merely because navigator.gpu exists.
          debug: (...args: unknown[]) => {
            for (const value of args) {
              const match = typeof value === 'string' && value.match(/offloaded (\d+)\/\d+ layers to GPU/);
              if (match) gpuLayers = Number(match[1]);
            }
          },
        },
      });
      runtime.setCompat({ wasm: compatWasm, worker: compatWorker });
      this.runtime = runtime;
      return runtime;
    };
    let runtime = createRuntime();
    try {
      const maxLength = head.metadata.max_length ?? 512;
      const options: LoadModelParams = {
        embeddings: true, pooling_type: 'mean', n_ctx: maxLength,
        n_batch: maxLength, n_ubatch: maxLength, n_parallel: 1,
        n_threads: threads, flash_attn: false, warmup: false,
      };
      const load = async (useGpu: boolean) => {
        // 99999 is stock wllama's default: offload all available layers.
        const params = { ...options, n_gpu_layers: useGpu ? 99999 : 0 };
        if (typeof source === 'string') {
          await runtime.loadModelFromUrl(source, {
            ...params,
            progressCallback: ({ loaded, total }) => onProgress?.(loaded, total),
          });
        } else {
          await runtime.loadModel(source, params);
        }
      };
      const probe = mode === 'auto' ? await probeWebGPU() : { available: false, reason: 'CPU only is selected' };
      const tryGpu = probe.available;
      cpuReason = probe.reason;
      try {
        await load(tryGpu);
      } catch (error) {
        if (!tryGpu) throw error;
        // Free the failed worker/device before retrying once on CPU. This also
        // handles browsers exposing WebGPU with an unusable adapter or driver.
        await this.unload();
        runtime = createRuntime();
        cpuFallback = true;
        cpuReason = `GPU loading failed: ${error instanceof Error ? error.message : String(error)}`;
        console.warn('Automatic model loading failed; retrying on CPU.', error);
        await load(false);
      }
      const metadata = runtime.getModelMetadata();
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(headText));
      const hash = Array.from(new Uint8Array(digest), v => v.toString(16).padStart(2, '0')).join('');
      if (metadata.meta['wizard_boxer.head_sha256'] !== hash) {
        throw new Error('These model files do not match. Use the GGUF and unchanged .head.json from the same export.');
      }
      if (metadata.meta['wizard_boxer.output'] !== 'mean-embeddings' || metadata.hparams.nEmbd !== head.embedding_size) {
        throw new Error('This GGUF is not a compatible encoder. Re-export it with gguf/convert.py.');
      }
      this.head = head;
      if (tryGpu && !cpuFallback && gpuLayers === 0) cpuReason = 'The runtime did not offload any layers to the GPU';
      if (gpuLayers > 0) cpuReason = undefined;
      return {
        threads: runtime.getNumThreads(), version: Wllama.getLibllamaVersion(),
        backend: gpuLayers > 0 ? 'webgpu' as const : 'cpu' as const,
        gpuLayers, cpuFallback, cpuReason,
      };
    } catch (error) {
      await this.unload();
      throw error;
    }
  }

  async score(text: string) {
    if (!this.runtime || !this.head) throw new Error('Load a detector first.');
    const prepared = normalizeText(text, this.head.metadata.mask_digits ?? false,
      this.head.metadata.collapse_whitespace ?? false);
    const allTokens = await this.runtime.tokenize(prepared, { addSpecial: true, parseSpecial: true });
    const tokens = truncateTokens(allTokens, this.head.metadata.max_length ?? 512, this.head.special_tokens.sep);
    if (tokens[0] !== this.head.special_tokens.cls || tokens.at(-1) !== this.head.special_tokens.sep) {
      throw new Error('The GGUF tokenizer did not produce the expected CLS / SEP tokens.');
    }
    const response = await this.runtime.createEmbedding({ input: tokens, embd_normalize: -1, encoding_format: 'float' });
    const embedding = response.data[0]?.embedding;
    if (response.data.length !== 1 || !Array.isArray(embedding)) throw new Error('Invalid embedding response.');
    return { ...classify(embedding, this.head), tokens: tokens.length, truncated: allTokens.length > tokens.length };
  }

  async unload() {
    const previous = this.runtime;
    this.runtime = null;
    this.head = null;
    await previous?.exit();
  }
}
