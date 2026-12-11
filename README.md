# Wizard Boxer web interface

Run Wizard Boxer's ModernBERT detector entirely in the browser using stock
[@wllama/wllama](https://github.com/ngxson/wllama), mean-pooled embeddings, and a
small JavaScript linear classifier. Text is processed locally in the browser.
The application bundles both the main and compatibility WASM;
it does not fetch runtime assets from a CDN.

## Run

Requires Node 22.18+ (or Node 24/26).

```sh
cd /home/doug/mlai/wizbox
npm install
npm run dev
```

Open http://127.0.0.1:5173 and click **Load bundled detector**, paste text, and click
**Analyze text**. The fully fine-tuned ModernBERT-base checkpoint
`v3_r1_ft` release is prepared as F16 in this workspace.
The model stays loaded until you unload it or close the page. Inference remains
entirely in the browser.

## Convert the model

The converter writes directly into `public/models/` and selects the model for
both development and the next production build. Run from this repository:

```sh
python -m pip install -r gguf/requirements.txt
python gguf/convert.py models/v3_r1_ft.safetensors \
  --llama-cpp ../llama.cpp --offline
npm run dev
```

F16 is the default. The command produces:

- `public/models/v3_r1_ft-f16.gguf`: encoder weights, about 286 MiB.
- `public/models/v3_r1_ft-f16.head.json`: FP32 classifier, preprocessing,
  thresholds, and provenance.
- `public/models/default.json`: selects the model for the app.

`models/` holds only the original upstream release files. Conversion removes
older GGUF/head pairs from `public/models/`. No intermediate GGUF or separate
copy command is needed. Readable filenames are retained; a content hash in the
download URL gives each export a fresh browser cache entry.

The matching `v3_r1_ft_meta.json` is discovered automatically. Use `--meta PATH`
for another metadata filename, or pass a training directory containing
`weights.pt` and `meta.json`. `--outtype f32` and `--outtype bf16` select other
precisions. `--outfile PATH.gguf` exports to another location; only exports into
this repository's `public/models/` update the app configuration.
See the [conversion guide](gguf/README.md) for details.

Click **Load bundled detector** to load the model. Add `--autoload` when
converting, or set `autoload` to `true` in `public/models/default.json`, to load
it automatically when the page opens. Rebuild after changing the model or its
configuration when deploying `dist/`.

## Inference behavior

`src/engine.ts` loads the model with `embeddings: true`, `pooling_type: 'mean'`,
automatic WebGPU acceleration, flash attention disabled, and context/batch/microbatch sizes equal
to the training token limit. Each call explicitly uses `embd_normalize: -1` and
pretokenized input. The linear layer computes `dot(weights, embedding) + bias`,
then applies sigmoid once. No L2 normalization or additional activation is used.

`src/detector.ts` ports `data_utils.py` and `predict.py`:

1. Normalize Unicode, quotes, newlines, link artifacts, and run-on punctuation.
2. Keep documents up to 380 words intact; otherwise make 300-word windows with
   250-word stride and 80-word minimum tail, as in Python. A shorter final tail
   is skipped, matching the current CLI.
3. Normalize each window again with the model's digit-masking setting. Models
   with `collapse_whitespace` also apply upstream PDF/whitespace cleanup before
   windowing and tokenization.
4. Use the GGUF tokenizer, include CLS/SEP, and truncate to the training token
   limit while preserving final SEP. Truncated windows are shown in the result.
5. Apply the saved operating threshold and aggregate by second-highest window
   (the CLI default), highest window, or mean. For one window, use its score.

## Build and host

```sh
npm run build
npm run preview
```

Serve `dist/` on HTTPS (or localhost). To enable multiple CPU threads, send these
headers on the app and its assets:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Vite development and preview servers already set them. Without cross-origin
isolation, the interface selects one thread. Keep WASM assets on the same origin
and serve `.wasm` as `application/wasm`. The build uses relative asset paths for
hosting in a subdirectory. Model files in `public/models/` are copied into
`dist/models/`, so hosting the build also hosts that selected model pair.
Large models still need substantial browser RAM; start with the base model.
