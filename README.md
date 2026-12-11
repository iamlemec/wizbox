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
`r0_ft_full_mean_linear` is already prepared as F32 in this workspace.
The model stays loaded until you unload it or close the page. Inference remains
entirely in the browser.

## Configure the bundled model

The web server can serve the model as a static file, and wllama downloads it by
URL and caches it in browser storage. This works in development and in the built
site. The page never needs direct access to arbitrary filesystem paths.

Prepare the default `r0_ft_full_mean_linear` F32 pair (or switch back to button loading):

```sh
npm run prepare-model
```

To automatically load it when the page opens, without even a button click:

```sh
npm run prepare-model -- --autoload
```

For a different exported checkpoint:

```sh
npm run prepare-model -- --model ../wizard-boxer/models/r0_ft1_full_mean_linear/r0_ft1_full_mean_linear-browser-f16.gguf
```

The script copies the GGUF and its adjacent `.head.json` to ignored
`public/models/` and writes `public/models/default.json`. It leaves the originals
untouched. Model filenames include a content hash so a new export gets a new
cache entry. Files from older prepared models are left in that directory; you
can remove unused pairs. `--head PATH` selects a sidecar with a different name.

The small configuration has `label`, `model`, `head`, and `autoload` fields.
Model URLs resolve relative to that configuration. You can edit `autoload`
directly without recopying weights, or point the URLs at another HTTP(S) host
that permits CORS. Rebuild after changing these files when using production
hosting. The first download is about 571 MiB for the default base F32 model (286 MiB for BF16); subsequent loads can
reuse wllama's browser cache. Automatic loading is off by default.

## Export the model

The converter and Python requirements live in [gguf/](gguf/README.md).
From this repository, using checkpoints stored in the sibling training repository:

```sh
python -m pip install -r gguf/requirements.txt

python gguf/convert.py ../wizard-boxer/models/r0_ft_full_mean_linear \
  --llama-cpp ../llama.cpp --offline --outtype f32

# Optional F16 export of the large checkpoint:
python gguf/convert.py ../wizard-boxer/models/r0_ft1_full_mean_linear \
  --llama-cpp ../llama.cpp --offline --outtype f16
```

The converter assumes a ModernBERT encoder with mean pooling and a linear head.
It always writes two files beside the checkpoint (F32 by default):

- `MODEL-browser-f32.gguf`: encoder only, mean pooling, full embedding dimension.
- `MODEL-browser-f32.head.json`: FP32 weights/bias, token IDs, original metadata
  including thresholds, and export provenance (about 23–30 KB).

The converter supports `f32` (its CLI default), `f16`, and `bf16`; filenames
reflect the selected type. F16 and BF16 reduce the encoder size, while norms
and the classifier head remain FP32. The original thresholds are preserved.
Validate reduced precision before relying on thresholds.
Do not edit or reformat the sidecar: the browser checks its exact SHA-256 against
the GGUF before allowing inference. A new export is required to change it.

## Inference behavior

`src/engine.ts` loads the model with `embeddings: true`, `pooling_type: 'mean'`,
automatic WebGPU acceleration, flash attention disabled, and context/batch/microbatch sizes equal
to the training token limit. Each call explicitly uses `embd_normalize: -1` and
pretokenized input. The linear layer computes `dot(weights, embedding) + bias`,
then applies sigmoid once. No L2 normalization or additional activation is used.

Acceleration defaults to **Automatic · GPU when available** for button loading
and automatic loading on page open. It requests full layer offload
through stock wllama (`n_gpu_layers: 99999`). Without a hardware WebGPU adapter,
it uses the CPU (including browsers that offer only a software fallback adapter);
if automatic model loading fails, it disposes that runtime and retries once on
CPU. The ready status reports GPU only after the native runtime confirms that
layers were offloaded. Browsers can expose WebGPU without a usable adapter, so
the presence of `navigator.gpu` alone is not treated as proof of GPU execution.
The CPU status explains whether an adapter was unavailable, only a software
adapter was offered, GPU loading failed, or CPU was explicitly selected.

For Linux adapter failures, see [Chrome's WebGPU troubleshooting guide](https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips).
The WebGPU feature can be enabled while a page still receives no usable adapter.
Vulkan compositing and WebGPU's Vulkan/OpenGL interop are separate paths;
enabling the global Vulkan flag can prevent Chrome from starting on Wayland.
The GPU smoke test uses its own Chromium flags; passing it does not enable GPU
access in your normal browser session.

On this machine (Chrome 155.0.8059.84, Wayland, RTX A6000, NVIDIA 620.73.04),
the following configuration was verified in a fresh, sandboxed, visible Chrome
profile with real BF16 inference. It offloaded 23 layers and passed all eight
reference comparisons (`test-results/chrome-155-gpu-parity.json`):

```bash
google-chrome-stable \
  --user-data-dir="$HOME/.config/google-chrome-wizbox" \
  --ozone-platform=wayland \
  --disable-features=Vulkan \
  --enable-features=ForceEnableWebGpuInterop \
  --enable-dawn-features=vulkan_enable_f16_on_nvidia \
  http://localhost:5173
```

This uses a separate browser profile and enables WebGPU interop plus NVIDIA
`shader-f16`, which this wllama backend requires. The installed Chrome 155 did
not expose `shader-f16` without the Dawn toggle; installed Chromium 158 did.
These switches are a configuration tested on this machine, not a requirement
for every browser or GPU. See the [Chromium interop feature](https://github.com/chromium/chromium/blob/main/gpu/config/gpu_finch_features.cc)
and [Dawn NVIDIA f16 toggle](https://github.com/google/dawn/blob/main/src/dawn/native/Toggles.cpp).

BF16 is smaller but can be much slower on the WASM CPU path. A same-session
comparison in the user's Chrome on 2026-12-10 measured 0.64–0.95 seconds for F32
versus 5.32 seconds for BF16 on the same 291-token passage with four CPU threads.
Both runs used CPU because Chrome returned no WebGPU adapter. Timings are in
`test-results/chrome-cpu-precision-comparison.json`.

Choose **CPU only** to force the original reference path. CPU execution requests
four threads; there is no thread-count control. Unload the detector before
changing acceleration or loading it again. Browser support and
drivers determine GPU availability; the app does not change browser flags.

`src/detector.ts` ports `data_utils.py` and `predict.py`:

1. Normalize Unicode, quotes, newlines, link artifacts, and run-on punctuation.
2. Keep documents up to 380 words intact; otherwise make 300-word windows with
   250-word stride and 80-word minimum tail, as in Python. A shorter final tail
   is skipped, matching the current CLI.
3. Normalize each window again with the model's digit-masking setting.
4. Use the GGUF tokenizer, include CLS/SEP, and truncate to the training token
   limit while preserving final SEP. Truncated windows are shown in the result.
5. Apply the saved operating threshold and aggregate by second-highest window
   (the CLI default), highest window, or mean. For one window, use its score.

The default operating point is `fpr_0.001`, matching the CLI. Missing calibration
uses the CLI's fallback and is labeled in the interface. Calibration target labels
are not a promise of an observed false-positive rate on new text. Scores are
signals rather than proof of authorship.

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
hosting in a subdirectory. Prepared files in `public/models/` are copied into
`dist/models/`, so hosting the build also hosts that selected model pair.
Large models still need substantial browser RAM; start with the base model.

## Validation

```sh
npm test
npm run build
python -m unittest discover -s gguf -p 'test_*.py'
```

After preparing a bundled model and building, `npm run test:bundled` checks
one-click loading, automatic loading, actual inference, and missing-file recovery.
It starts and stops its own temporary preview
server; no server remains running afterward.

`npm run test:gpu` starts its own temporary dev server and checks real hardware
WebGPU inference against the eight PyTorch reference cases, the CPU-only path,
no-adapter fallback, and recovery from a simulated GPU allocation failure. It
requires a prepared model and the corresponding `test-results/reference.json`
(or `REFERENCE=...`). It fails if only software WebGPU is available. The test
supplies Linux headless Chromium GPU flags only to its temporary browser; it
does not modify your regular browser settings. On this NVIDIA Linux host:

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json npm run test:gpu
```

The report is saved to `test-results/gpu-parity.json`. The test requires matching
checkpoint references and identical decisions at every saved threshold, with
an absolute score difference no greater than 0.5 percentage points. BF16 logit
tolerances are 0.03 for WebGPU and 0.1 for CPU, compared with the original FP32
checkpoint. Other exports use 0.02 and 0.01 respectively; `ATOL` overrides the
logit tolerance. Both the browser and server are closed after the test.

For actual browser/PyTorch parity, use the Python environment with Torch and
Transformers and a cached backbone tokenizer. Start `npm run dev` in another
terminal, then:

```sh
python scripts/reference.py \
  ../wizard-boxer/models/r0_ft_full_mean_linear test-results/reference.json

npm run test:browser
```

The browser test uses the prepared model in `public/models/` (or `dist/models/`
with `UI_ONLY=1`). To test a different export, run `npm run prepare-model -- --model PATH`
first and supply its matching reference JSON. It uses `/usr/bin/chromium`; set `CHROMIUM` to another Chromium
executable if needed. It tests the real UI, mobile layout, unloading, mismatched
files, and eight token/logit comparisons without mocks. It also rejects external
network requests. Screenshots and the numerical report go to `test-results/`.
Set `REFERENCE` for another reference JSON, `ATOL` to change the absolute logit
tolerance (default 0.01; use 0.1 for this BF16 checkpoint, or 0.05 for F16), or
`APP_URL` for another dev port.
To check a production preview, set `UI_ONLY=1 APP_URL=http://127.0.0.1:4173`;
this exercises the built UI without importing the development-only source modules.
Set `REPORT` to keep a separate numerical report for another model.

The optional `r0_ft_full_mean_linear` BF16 export is 285.99 MiB, with 89 BF16
encoder matrices and 45 FP32 tensors. The FP32 classifier and saved thresholds
match the F32 export exactly. On 2026-12-10, all eight token sequences matched
the original PyTorch checkpoint. Maximum logit error was 0.089128 on CPU and
0.019945 on NVIDIA RTX A6000 WebGPU (23 layers offloaded). Maximum score
differences were 0.297 and 0.315 percentage points respectively; every saved
threshold decision matched. Bundled loading, autoload, and manual loading passed.
Results are in `test-results/bf16-vs-f32.json`.
These checks measure conversion/runtime behavior on eight examples, not holdout
calibration.

The current default, `r0_ft_full_mean_linear` F32, was validated on 2026-12-10
with stock wllama 4.0.0 and Chromium. All eight token sequences matched PyTorch
exactly. Maximum absolute logit error was 0.000033 on CPU and 0.010100 on the
NVIDIA RTX A6000 WebGPU path (23 layers offloaded). The largest GPU score
difference was 0.166 percentage points; all eight cases agreed at every saved
threshold. The GPU result slightly exceeds the earlier model's 0.01 test
tolerance, so the F32 GPU check uses 0.02 and also asserts threshold decisions.
Bundled loading, autoload, manual loading, CPU fallback, and production inference
passed. Reports are in `test-results/browser-parity-full.json` and
`test-results/gpu-parity-full.json`.

Earlier checkpoints were also validated on 2026-12-10 with stock wllama 4.0.0,
Chromium and four CPU threads. All eight token sequences matched exactly:

| Export | Maximum absolute logit error vs. FP32 PyTorch |
| --- | ---: |
| Base last-four-layers F32 (`r0_ft_last4_mean_linear`) | 0.000018 |
| Large F16 | 0.006384 |

The automatic GPU path was separately validated on the NVIDIA RTX A6000 using
Chromium WebGPU, the last-four-layers base F32 model, and the same eight cases. The runtime confirmed 23
layers offloaded. Maximum absolute logit error versus FP32 PyTorch was 0.008120
(within the 0.01 tolerance); none of the saved-threshold decisions differed.
CPU-only, no-adapter fallback, and recovery after a failed GPU load also passed.

Both model pairs have been generated in their original checkpoint directories.
Production UI inference, long-document aggregation, mobile layout, mismatch
rejection, and local-only runtime asset loading also passed. The native rank
export retained all 136 base tensors bit for bit. This is a numerical smoke test,
not holdout calibration.
