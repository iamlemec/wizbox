# ModernBERT browser export

Convert a Wizard Boxer `weights.pt` + `meta.json` checkpoint into an encoder
GGUF and a small JSON linear head for stock wllama. The converter assumes a
full ModernBERT encoder with mean pooling and a single-output linear head.

## Convert and bundle

Run from the wizbox repository root. Checkpoints can remain in the sibling
training repository:

```sh
python -m pip install -r gguf/requirements.txt

python gguf/convert.py ../wizard-boxer/models/r0_ft_full_mean_linear \
  --llama-cpp ../llama.cpp --offline

npm run prepare-model
npm run dev
```

Click **Load bundled detector** to load the model. Conversion always produces:

- `MODEL-browser-f32.gguf`: the encoder, with MEAN pooling and its full embedding dimension.
- `MODEL-browser-f32.head.json`: FP32 linear weights and bias, CLS/SEP token IDs,
  preprocessing settings, saved thresholds, and export provenance.

Files are written beside the checkpoint by default. `--outfile PATH.gguf`
chooses another destination; `--force` replaces an existing pair. The
`-browser-` filenames are retained for compatibility with prepared models.

F32 is the default. Use `--outtype f16` or `--outtype bf16` for smaller encoder
matrices; norms and the JSON head remain FP32. To bundle a different export:

```sh
python gguf/convert.py ../wizard-boxer/models/r0_ft1_full_mean_linear \
  --llama-cpp ../llama.cpp --offline --outtype f16

npm run prepare-model -- --model \
  ../wizard-boxer/models/r0_ft1_full_mean_linear/r0_ft1_full_mean_linear-browser-f16.gguf
```

The converter uses `conversion/bert.py` and `gguf-py` from the supplied
llama.cpp checkout. Only backbone configuration and tokenizer assets are
downloaded; encoder weights come from the trained checkpoint. `--offline`
uses cached assets. `--backbone-dir PATH` supplies local assets, or
`--revision COMMIT` pins their Hugging Face revision.

The GGUF records the SHA-256 of the exact JSON sidecar. Keep the files together
and preserve the JSON bytes. Exports are written to temporary files before
replacing the destination pair.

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

`preprocessing.py` mirrors the training repository's text normalization.
The browser implements the same cleanup, word windows, CLS/SEP-preserving
truncation, saved thresholds, and document aggregation.

## Validation

```sh
python -m unittest discover -s gguf -p 'test_*.py'
python scripts/reference.py \
  ../wizard-boxer/models/r0_ft_full_mean_linear test-results/reference.json

# With the prepared model served by npm run dev:
npm run test:browser
```

The browser test compares token IDs and logits against eight FP32 PyTorch
reference cases, including Unicode cleanup, empty text, and truncation.
Use the matching checkpoint when generating references. Set `ATOL=0.05` for
F16 or `ATOL=0.1` for BF16 CPU comparisons. See the [main README](../README.md)
for bundled loading and GPU checks.

## License

The conversion tools and copied preprocessing helper retain Wizard Boxer's
[MIT license](LICENSE).
