#!/usr/bin/env python3
"""Export a ModernBERT mean/linear checkpoint as a browser GGUF and JSON head."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer


def load_checkpoint(model_dir: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    state = torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True, mmap=True)
    return meta, state


def resolve_backbone(meta: dict, backbone_dir: Path | None, revision: str | None, offline: bool) -> Path:
    if backbone_dir is not None:
        return backbone_dir.resolve()
    # Fetch only config/tokenizer assets, never the pretrained model weights.
    return Path(snapshot_download(
        meta["backbone"], revision=revision, local_files_only=offline,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"],
    ))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def linear_head_payload(meta: dict, state: dict[str, torch.Tensor], tokenizer,
                        provenance: dict) -> dict:
    """Portable FP32 head; the input is the *unnormalized* masked mean."""
    weight = state["head.weight"].detach().float().cpu()
    bias = state["head.bias"].detach().float().cpu()
    return {
        "format": "wizard-boxer-linear-v1",
        "embedding_size": weight.shape[1],
        "pooling": "mean",
        "normalize_embeddings": False,
        "weights": weight[0].tolist(),
        "bias": bias.item(),
        "special_tokens": {"cls": tokenizer.cls_token_id, "sep": tokenizer.sep_token_id},
        "metadata": meta,
        "provenance": provenance,
    }


def convert(args: argparse.Namespace) -> Path:
    model_dir = args.model.resolve()
    outfile = (args.outfile or model_dir / f"{model_dir.name}-browser-{args.outtype}.gguf").resolve()
    headfile = outfile.with_suffix(".head.json")
    llama_cpp = args.llama_cpp.resolve()
    sys.path[:0] = [str(llama_cpp / "gguf-py"), str(llama_cpp)]
    import gguf
    from conversion.bert import ModernBertModel

    meta, state = load_checkpoint(model_dir)
    backbone_dir = resolve_backbone(meta, args.backbone_dir, args.revision, args.offline)
    config = AutoConfig.from_pretrained(backbone_dir, local_files_only=True, trust_remote_code=False)
    max_length = meta.get("max_length", 512)
    tensors = {name.removeprefix("encoder."): tensor for name, tensor in state.items()
               if name.startswith("encoder.")}
    hparams = json.loads((backbone_dir / "config.json").read_text(encoding="utf-8"))
    hparams.update({
        "architectures": ["ModernBertModel"],
        "max_position_embeddings": max_length,
        # ModernBERT's actual LayerNorm uses norm_eps.
        "layer_norm_eps": config.norm_eps,
    })
    hparams.pop("id2label", None)
    hparams.pop("classifier_pooling", None)
    provenance = {
        "checkpoint": model_dir.name,
        "weights_sha256": sha256(model_dir / "weights.pt"),
        "backbone": meta["backbone"],
        "backbone_revision": args.revision,
        "backbone_snapshot": backbone_dir.name if backbone_dir.parent.name == "snapshots" else None,
        "backbone_config": json.loads((backbone_dir / "config.json").read_text(encoding="utf-8")),
        "tokenizer_sha256": sha256(backbone_dir / "tokenizer.json"),
        "outtype": args.outtype,
        "output_mode": "mean-embeddings",
    }
    try:
        provenance["llama_cpp_commit"] = subprocess.check_output(
            ["git", "-C", str(llama_cpp), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        provenance["llama_cpp_commit"] = None

    tokenizer = AutoTokenizer.from_pretrained(backbone_dir, local_files_only=True, trust_remote_code=False)
    head = linear_head_payload(meta, state, tokenizer, provenance)
    # Bind the exact JSON head to the GGUF, including preprocessing and thresholds.
    head_json = json.dumps(head, sort_keys=True, indent=2, allow_nan=False) + "\n"
    head_hash = hashlib.sha256(head_json.encode("utf-8")).hexdigest()

    class DetectorModel(ModernBertModel):
        model_arch = ModernBertModel.model_arch

        def index_tensors(self, remote_hf_model_id=None):
            return {name: (lambda value=value: value) for name, value in tensors.items()}

        def set_gguf_parameters(self):
            super().set_gguf_parameters()
            self.gguf_writer.add_pooling_type(gguf.PoolingType.MEAN)
            self.gguf_writer.add_embedding_length_out(config.hidden_size)
            self.gguf_writer.add_string("wizard_boxer.metadata", json.dumps(meta, sort_keys=True))
            self.gguf_writer.add_string("wizard_boxer.export", json.dumps(provenance, sort_keys=True))
            self.gguf_writer.add_string("wizard_boxer.output", "mean-embeddings")
            self.gguf_writer.add_string("wizard_boxer.head_sha256", head_hash)
            self.gguf_writer.add_bool("wizard_boxer.normalize_embeddings", False)

    ftype = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
             "bf16": gguf.LlamaFileType.MOSTLY_BF16}[args.outtype]
    outfile.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the destination, then rename; failures leave an existing GGUF intact.
    with tempfile.TemporaryDirectory(prefix=".wizard-boxer-", dir=outfile.parent) as tmp:
        pending = Path(tmp) / "model.gguf"
        # llama.cpp uses this name substring to enable [MASK]'s lstrip attribute.
        exporter = DetectorModel(backbone_dir, ftype, pending, hparams=hparams,
                                 model_name=f"Wizard Boxer modern-bert {model_dir.name}", eager=True)
        exporter.write()
        pending_head = Path(tmp) / "model.head.json"
        pending_head.write_text(head_json, encoding="utf-8")
        # Each rename is atomic. A crash between them is detected by head_sha256.
        os.replace(pending, outfile)
        os.replace(pending_head, headfile)
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Directory containing weights.pt and meta.json")
    parser.add_argument("--llama-cpp", type=Path, required=True, help="Recent llama.cpp source checkout")
    parser.add_argument("--outfile", type=Path, help="Default: MODEL/MODEL-browser-OUTTYPE.gguf")
    parser.add_argument("--outtype", choices=("f32", "f16", "bf16"), default="f32")
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument("--backbone-dir", type=Path, help="Local backbone config/tokenizer directory")
    backbone.add_argument("--revision", help="Hugging Face backbone revision; pin this for reproducible exports")
    parser.add_argument("--offline", action="store_true", help="Use cached/local config and tokenizer only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        output = convert(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.head.json')}")
    print("Output is an unnormalized mean embedding. Apply the JSON linear head in JavaScript.")


if __name__ == "__main__":
    main()
