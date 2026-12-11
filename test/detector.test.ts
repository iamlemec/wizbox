import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeText, makeWindows, words, truncateTokens, classify, aggregate, parseHead, resolveThreshold } from '../src/detector.ts';

const valid = () => ({
  format: 'wizard-boxer-linear-v1', embedding_size: 2, pooling: 'mean', normalize_embeddings: false,
  weights: [0.5, -0.25], bias: 0.125, special_tokens: { cls: 1, sep: 2 },
  metadata: { model_type: 'neural-finetune', backbone: 'ModernBERT', max_length: 512, thresholds: { 'fpr_0.001': 0.95 } },
  provenance: { checkpoint: 'test', output_mode: 'mean-embeddings', outtype: 'f32' },
});

test('Python text cleanup ordering, Unicode decimal masking and whitespace', () => {
  assert.equal(normalizeText("  “ﬁnal”\r\n\r\n\r\n[link](_URL_12_) End.Start ``2026''  "), '"final"\n\nlink End. Start "2026"');
  assert.equal(normalizeText('Price 1,234.50 / ١٢٣ / ２５ / _URL_١٢_', true), 'Price 0 / 0 / 0 /');
  assert.deepEqual(words('a\u0085b\u001cc\ufeffd'), ['a', 'b', 'c\ufeffd']);
  assert.equal(normalizeText('\u0085 hello \u001f'), 'hello');
});

test('window boundaries match Python at the 380-word cutoff and short tail', () => {
  const doc = (n: number) => Array.from({ length: n }, (_, i) => `w${i}`).join(' ');
  assert.deepEqual(makeWindows(doc(380)).map(w => [w.start, w.end]), [[0, 380]]);
  assert.deepEqual(makeWindows(doc(381)).map(w => [w.start, w.end]), [[0, 300], [250, 381]]);
  assert.deepEqual(makeWindows(doc(800)).map(w => [w.start, w.end]), [[0, 300], [250, 550], [500, 800]]);
  assert.deepEqual(makeWindows(doc(801)).map(w => [w.start, w.end]), [[0, 300], [250, 550], [500, 800]]);
  assert.equal(makeWindows('a\n\nb')[0].text, 'a\n\nb');
});

test('truncation retains the final SEP, including literal SEP within input', () => {
  assert.deepEqual(truncateTokens([1, 9, 2, 8, 7, 2], 5, 2), [1, 9, 2, 8, 2]);
  assert.deepEqual(truncateTokens([1, 9, 2], 3, 2), [1, 9, 2]);
  assert.deepEqual(truncateTokens([1, 9, 2], 2, 2), [1, 2]);
});

test('linear head uses raw embedding magnitude and applies sigmoid once', () => {
  const head = parseHead(JSON.stringify(valid()));
  const actual = classify([2, -3], head);
  assert.equal(actual.logit, 1.875);
  assert.ok(Math.abs(actual.p - 0.8670357598021706) < 1e-12);
  assert.equal(classify([1000], { weights: [1], bias: 0 }).p, 1);
  assert.equal(classify([-1000], { weights: [1], bias: 0 }).p, 0);
  assert.throws(() => classify([1], head), /Expected 2/);
  assert.throws(() => classify([NaN, 1], head), /embedding values/);
});

test('reject mismatched schema, normalized, malformed, and rank exports', () => {
  const bf16 = valid();
  bf16.provenance.outtype = 'bf16';
  assert.deepEqual(parseHead(JSON.stringify(bf16)), bf16);
  for (const change of [
    { normalize_embeddings: true }, { embedding_size: 3 }, { bias: null },
    { weights: [0, null] }, { special_tokens: { cls: -1, sep: 2 } },
    { metadata: { ...valid().metadata, max_length: 1 } },
    { metadata: { ...valid().metadata, thresholds: { test: 1.2 } } },
    { provenance: { output_mode: 'rank-logit' } },
    { provenance: { ...valid().provenance, outtype: 'unknown' } },
  ]) assert.throws(() => parseHead(JSON.stringify({ ...valid(), ...change })));
});

test('threshold fallback and multi-window decision follow predict.py', () => {
  const head = parseHead(JSON.stringify(valid()));
  assert.equal(resolveThreshold(head, 'fpr_0.0001'), 0.95);
  assert.equal(resolveThreshold(head, 'thr_0.5'), 0.5);
  assert.equal(aggregate([0.99], 0.95).verdict, 'AI');
  assert.equal(aggregate([0.99, 0.2, 0.8], 0.95).verdict, 'HUMAN');
  assert.equal(aggregate([0.99, 0.95, 0.1], 0.95).flagged, 2);
  assert.equal(aggregate([0.99, 0.2], 0.95, 'max').p, 0.99);
  assert.equal(aggregate([0.8, 0.2], 0.5, 'mean').verdict, 'AI');
  assert.throws(() => aggregate([], 0.5));
});
