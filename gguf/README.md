# ModernBERT browser export

Convert a Wizard Boxer `weights.pt` + `meta.json` training checkpoint or a
released `.safetensors` + `_meta.json` pair into an encoder GGUF and a small
JSON linear head for stock wllama. The converter assumes a full ModernBERT
encoder with mean pooling and a single-output linear head; legacy delta-only
releases are not supported.

## Convert and run

Run from the wizbox repository root with the latest release in `models/`:

```sh
python -m pip install -r gguf/requirements.txt
python gguf/convert.py models/v3_r1_ft.safetensors --offline
npm run dev
```

Conversion defaults to F32 for browser GPU compatibility and writes directly into this repository's
`public/models/`:

- `v3_r1_ft-f32.gguf`: encoder with MEAN pooling and its full embedding dimension.
- `v3_r1_ft-f32.head.json`: FP32 classifier, token IDs, preprocessing, thresholds,
  and provenance.
- `default.json`: selects the exported pair for the app, with a versioned URL
  to avoid stale browser caches.

Click **Load bundled detector** to load the model. Add `--autoload` to the
conversion command to load it automatically on page open. Older GGUF/head pairs
in `public/models/` are removed after the new pair and configuration are ready.

The converter discovers `v3_r1_ft_meta.json` beside the source weights.
`--meta PATH.json` selects metadata explicitly, for example after renaming a
download. If `<stem>_meta.json` is absent, it falls back to adjacent `meta.json`.
A directory with exactly one `.safetensors` file also works; directories with
multiple releases require an explicit weights path. In a training directory,
`weights.pt` takes precedence. Export provenance hashes the actual input weights.

Use `--outtype f16` or `--outtype bf16` for another precision; norms and the JSON
head remain FP32. An FP32 export of an FP16 release retains the release's original
precision. `--outfile PATH.gguf` chooses a different output filename or directory.
Exports outside `public/models/` produce only the GGUF/head pair and leave the
app configuration alone.

The converter uses the published Python `gguf` package and the local
`modernbert.py` exporter; no llama.cpp checkout is needed. Only backbone
configuration and tokenizer assets are downloaded; encoder weights come from the
trained checkpoint. `--offline`
uses cached assets. `--backbone-dir PATH` supplies local assets, or
`--revision COMMIT` pins their Hugging Face revision.

The exporter validates the full encoder tensor set and shapes, preserves the
ModernBERT byte-level BPE tokenizer, and records the installed `gguf` version
in the export provenance. Other tokenizer architectures are rejected.

If `gguf` was previously installed in editable mode from a llama.cpp checkout,
replace that installation with the published package:

```sh
python -m pip install --force-reinstall --no-deps gguf==0.19.0
```

The browser loads the configured GGUF and JSON head directly. Exports are
written to temporary files before replacing the destination pair.

## Inference

The GGUF returns an unnormalized mean embedding. The browser applies the
separate linear head, followed by sigmoid:

```js
await wllama.loadModelFromUrl(modelUrl, {
  embeddings: true,
  pooling_type: 'mean',
  n_ctx: head.metadata.max_length,
  n_batch: head.metadata.max_length,
  n_ubatch: head.metadata.max_length,
  n_parallel: 1,
  n_gpu_layers: 0, // CPU reference; the app selects GPU when available.
  flash_attn: false,
});
const response = await wllama.createEmbedding({
  input: preparedTokenIds, embd_normalize: -1, encoding_format: 'float',
});
const embedding = response.data[0].embedding;
const logit = embedding.reduce((sum, x, i) => sum + x * head.weights[i], head.bias);
const p_ai = 1 / (1 + Math.exp(-logit));
```

The browser follows the training repository's text cleanup, word windows, CLS/SEP-preserving
truncation, saved thresholds, and document aggregation. Releases with
`collapse_whitespace: true` enable upstream PDF cleanup (line-break hyphens,
footnote markers, and whitespace collapse) before tokenization and windowing.

## License

The conversion tools retain Wizard Boxer's
[MIT license](LICENSE).
