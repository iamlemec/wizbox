export interface LinearHead {
  format: 'wizard-boxer-linear-v1';
  embedding_size: number;
  pooling: 'mean';
  normalize_embeddings: false;
  weights: number[];
  bias: number;
  special_tokens: { cls: number; sep: number };
  metadata: {
    model_type: string;
    backbone: string;
    max_length?: number;
    mask_digits?: boolean;
    collapse_whitespace?: boolean;
    pooling?: string;
    head_type?: string;
    thresholds?: Record<string, number>;
  };
  provenance: { checkpoint: string; output_mode: string; outtype: string };
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
export function parseHead(text: string): LinearHead {
  const h = JSON.parse(text);
  if (h?.format !== 'wizard-boxer-linear-v1' || h.pooling !== 'mean' || h.normalize_embeddings !== false) {
    throw new Error('Choose a wizard-boxer .head.json file with unnormalized mean pooling.');
  }
  if (!Number.isInteger(h.embedding_size) || h.embedding_size < 1 ||
      !Array.isArray(h.weights) || h.weights.length !== h.embedding_size ||
      !h.weights.every(finite) || !finite(h.bias)) {
    throw new Error('The classifier has invalid weights or dimensions.');
  }
  const m = h.metadata;
  if (!m || m.model_type !== 'neural-finetune' || typeof m.backbone !== 'string' ||
      (m.pooling ?? 'mean') !== 'mean' || (m.head_type ?? 'linear') !== 'linear' ||
      (m.mask_digits !== undefined && typeof m.mask_digits !== 'boolean') ||
      (m.collapse_whitespace !== undefined && typeof m.collapse_whitespace !== 'boolean') ||
      !Number.isInteger(m.max_length ?? 512) || (m.max_length ?? 512) < 2 ||
      (m.max_length ?? 512) > 8192 || !h.provenance ||
      h.provenance.output_mode !== 'mean-embeddings' ||
      typeof h.provenance.checkpoint !== 'string' ||
      !['f32', 'f16', 'bf16'].includes(h.provenance.outtype)) {
    throw new Error('This is not a compatible encoder export. Re-export it with gguf/convert.py.');
  }
  if (m.thresholds !== undefined && (typeof m.thresholds !== 'object' || m.thresholds === null ||
      Array.isArray(m.thresholds) || !Object.values(m.thresholds).every(v => finite(v) && v >= 0 && v <= 1))) {
    throw new Error('Classifier thresholds must be finite probabilities.');
  }
  if (![h.special_tokens?.cls, h.special_tokens?.sep].every(v => Number.isInteger(v) && v >= 0)) {
    throw new Error('The classifier is missing CLS / SEP token IDs.');
  }
  return h;
}

// Python str.isspace(): JS \s additionally includes BOM and omits NEL / U+001C–1F.
const whitespace = /[\p{White_Space}\u001c-\u001f]+/u;
export const words = (text: string) => text.split(whitespace).filter(Boolean);
const trim = (text: string) => text.replace(/^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu, '');

/** Port of wizard-boxer/data_utils.py. Keep ordering identical. */
export function normalizeText(text: string, maskDigits = false, collapseWhitespace = false): string {
  let result = text.normalize('NFKC')
    .replace(/\r\n?/g, '\n');
  if (collapseWhitespace) {
    result = result
      .replace(/([A-Za-z])-[\p{White_Space}\u001c-\u001f]*\n[\p{White_Space}\u001c-\u001f]*([a-z])/gu, '$1$2')
      .replace(/(?<=[A-Za-z)"'])([.?!,;])(\p{Decimal_Number}{1,3})(?=[\p{White_Space}\u001c-\u001f]|$)/gu, '$1');
  }
  result = result
    .replace(/\[([^\]]+)\]\(_URL_\p{Decimal_Number}+_\)/gu, '$1')
    .replace(/_URL_\p{Decimal_Number}+_/gu, '')
    .replace(/([a-z])\.([A-Z][a-z])/g, '$1. $2')
    .replace(/``|''/g, '"')
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"');
  if (maskDigits) result = result.replace(/\p{Decimal_Number}+(?:[.,]\p{Decimal_Number}+)*/gu, '0');
  if (collapseWhitespace) return trim(result.replace(/[\p{White_Space}\u001c-\u001f]+/gu, ' '));
  return trim(result.replace(/\n{3,}/g, '\n\n'));
}

export interface TextWindow { start: number; end: number; text: string }
export function makeWindows(text: string): TextWindow[] {
  const w = words(text);
  if (w.length <= 380) return [{ start: 0, end: w.length, text }];
  const windows: TextWindow[] = [];
  for (let start = 0; start < w.length; start += 250) {
    const end = Math.min(w.length, start + 300);
    if (windows.length && end - start < 80) break;
    windows.push({ start, end, text: w.slice(start, end).join(' ') });
    if (end === w.length) break;
  }
  return windows;
}

export function truncateTokens(tokens: number[], maxLength: number, sep: number): number[] {
  if (!Number.isInteger(maxLength) || maxLength < 2) throw new Error('Invalid token limit.');
  return tokens.length <= maxLength ? tokens : [...tokens.slice(0, maxLength - 1), sep];
}

export function classify(embedding: number[], head: Pick<LinearHead, 'weights' | 'bias'>) {
  if (embedding.length !== head.weights.length || !embedding.every(finite)) {
    throw new Error(`Expected ${head.weights.length} embedding values; received ${embedding.length}. Check the GGUF export.`);
  }
  let logit = head.bias;
  for (let i = 0; i < embedding.length; i++) logit += embedding[i] * head.weights[i];
  if (!Number.isFinite(logit)) throw new Error('The classifier returned a non-finite logit.');
  const p = logit >= 0 ? 1 / (1 + Math.exp(-logit)) : Math.exp(logit) / (1 + Math.exp(logit));
  return { logit, p };
}

export function resolveThreshold(head: LinearHead, point: string): number {
  const thresholds = head.metadata.thresholds ?? {};
  if (Object.hasOwn(thresholds, point)) return thresholds[point];
  if (point === 'fpr_0.0001') return Math.max(0.9, thresholds['fpr_0.001'] ?? 0.5);
  return thresholds['thr_0.5'] ?? 0.5;
}

export type PaperRule = 'k2' | 'max' | 'mean';
export function aggregate(scores: number[], threshold: number, rule: PaperRule = 'k2') {
  if (!scores.length || !scores.every(v => finite(v) && v >= 0 && v <= 1)) throw new Error('No valid window scores.');
  const sorted = [...scores].sort((a, b) => b - a);
  const max = sorted[0], k2 = sorted[1] ?? max;
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  const p = rule === 'k2' ? k2 : rule === 'max' ? max : mean;
  return { p, max, k2, mean, flagged: scores.filter(p => p >= threshold).length, verdict: p >= threshold ? 'AI' : 'HUMAN' };
}
