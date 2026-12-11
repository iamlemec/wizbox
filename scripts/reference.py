"""Write CPU FP32 checkpoint reference scores for the browser integration check.

python scripts/reference.py ../wizard-boxer/models/r0_ft_full_mean_linear test-results/reference.json
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('checkpoint', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gguf'))
from convert import load_checkpoint, resolve_backbone
from preprocessing import normalize_text

TEXTS = [
    "The rain stopped just before we reached the station. I left my umbrella on the train anyway.",
    "Artificial intelligence offers significant opportunities to enhance productivity across a wide range of industries.",
    "She said, \u201cIt\u2019s 2026\u2014isn\u2019t it?\u201d The \ufb01nal price was 1,234.50 euros.\r\n\r\nNext page.",
    "A [reference](_URL_12_) and a bare _URL_7_. End.Start here. ``Quoted'' text.",
    "First paragraph.\n\nSecond paragraph with\ttabs,    spaces, caf\u00e9 and na\u00efve remarks.",
    "",  # Only special tokens; useful for checking mean-pooling membership.
    "[CLS] These words contain literal special-token spellings: [SEP] and [MASK].",
    "A long passage about the garden and the changing seasons. " * 80,
]

torch.set_num_threads(4)
meta, state = load_checkpoint(args.checkpoint)
backbone = resolve_backbone(meta, None, None, True)
tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
config = AutoConfig.from_pretrained(backbone, local_files_only=True)
config._attn_implementation = 'eager'
config.reference_compile = False
encoder = AutoModel.from_config(config).eval()
encoder.load_state_dict({k.removeprefix('encoder.'): v for k, v in state.items() if k.startswith('encoder.')}, strict=True)
texts = TEXTS
normalized = [normalize_text(t, mask_digits=meta.get('mask_digits', False)) for t in texts]
tokens = tokenizer(normalized, truncation=True, max_length=meta.get('max_length', 512))['input_ids']
batch = tokenizer.pad({'input_ids': tokens}, padding=True, return_tensors='pt')
with torch.inference_mode():
    hidden = encoder(**batch).last_hidden_state
    mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1)
    logits = torch.nn.functional.linear(pooled, state['head.weight'].float(), state['head.bias'].float()).squeeze(-1)
rows = [{'text': text, 'normalized': norm, 'tokens': ids, 'logit': logit} for text, norm, ids, logit in zip(texts, normalized, tokens, logits.tolist())]
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({'checkpoint': args.checkpoint.name, 'samples': rows}, indent=2) + '\n')
print(f'Wrote {len(rows)} reference scores to {args.output}')
