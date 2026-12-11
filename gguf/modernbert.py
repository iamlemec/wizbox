"""Write the ModernBERT encoder used by Wizard Boxer with the PyPI gguf package."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import gguf
import torch


def encoder_shapes(config) -> dict[str, tuple[int, ...]]:
    """Expected Hugging Face ModernBERT tensors, excluding the separate classifier."""
    if config.model_type != "modernbert":
        raise ValueError(f"Expected a ModernBERT backbone, got {config.model_type!r}")
    if config.norm_bias or config.attention_bias or config.mlp_bias:
        raise ValueError("The browser runtime requires a ModernBERT encoder without biases")
    hidden, intermediate = config.hidden_size, config.intermediate_size
    if hidden % config.num_attention_heads:
        raise ValueError("ModernBERT hidden size must be divisible by its attention head count")
    shapes = {"embeddings.tok_embeddings.weight": (config.vocab_size, hidden)}

    def norm(name: str) -> None:
        shapes[f"{name}.weight"] = (hidden,)

    def linear(name: str, rows: int, columns: int) -> None:
        shapes[f"{name}.weight"] = (rows, columns)

    norm("embeddings.norm")
    norm("final_norm")
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}"
        # The embedding normalization replaces attention normalization in block 0.
        if layer:
            norm(f"{prefix}.attn_norm")
        norm(f"{prefix}.mlp_norm")
        linear(f"{prefix}.attn.Wqkv", 3 * hidden, hidden)
        linear(f"{prefix}.attn.Wo", hidden, hidden)
        linear(f"{prefix}.mlp.Wi", 2 * intermediate, hidden)
        linear(f"{prefix}.mlp.Wo", hidden, intermediate)
    return shapes


def validate_encoder(tensors: dict[str, torch.Tensor], config) -> None:
    expected = encoder_shapes(config)
    missing, extra = expected.keys() - tensors.keys(), tensors.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Expected a complete ModernBERT encoder; missing={sorted(missing)}, unexpected={sorted(extra)}")
    for name, shape in expected.items():
        tensor = tensors[name]
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"Invalid encoder tensor {name}: expected floating-point {shape}, got {tuple(tensor.shape)} {tensor.dtype}")


def write_tokenizer(writer: gguf.GGUFWriter, backbone_dir: Path, tokenizer, vocab_size: int) -> None:
    data = json.loads((backbone_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model, pre = data.get("model", {}), data.get("pre_tokenizer", {})
    normalizer = data.get("normalizer")
    if (model.get("type") != "BPE" or pre.get("type") != "ByteLevel" or
            not pre.get("use_regex", True) or pre.get("add_prefix_space", False) or
            model.get("continuing_subword_prefix") or model.get("end_of_word_suffix") or
            model.get("byte_fallback", False) or model.get("dropout") or
            normalizer not in (None, {"type": "NFC"})):
        raise ValueError("Expected the ModernBERT byte-level BPE tokenizer with optional NFC normalization")

    vocab = tokenizer.get_vocab()
    if not vocab or min(vocab.values()) < 0 or max(vocab.values()) >= vocab_size:
        raise ValueError("Tokenizer token IDs do not fit the encoder vocabulary")
    tokens = [f"[PAD{index}]" for index in range(vocab_size)]
    types = [gguf.TokenType.UNUSED] * vocab_size
    added = tokenizer.added_tokens_decoder
    for token, index in vocab.items():
        token_type = gguf.TokenType.NORMAL
        if index in added:
            entry = added[index]
            if not entry.normalized:
                token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))
            token_type = gguf.TokenType.CONTROL if entry.special else gguf.TokenType.USER_DEFINED
        tokens[index], types[index] = token, token_type

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("modern-bert")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    special = gguf.SpecialVocab(backbone_dir, load_merges=True, n_vocab=vocab_size,
                               special_token_types=("bos", "eos", "unk", "sep", "pad", "mask"))
    if not special.merges:
        raise ValueError("The ModernBERT tokenizer has no BPE merges")
    special.add_to_gguf(writer)
    # These runtime keys are newer than gguf 0.19's convenience methods.
    writer.add_bool("tokenizer.ggml.normalizer.nfc", normalizer is not None)
    writer.add_bool("tokenizer.ggml.clean_spaces", tokenizer.clean_up_tokenization_spaces)


def write_encoder(outfile: Path, tensors: dict[str, torch.Tensor], config, backbone_dir: Path,
                  tokenizer, meta: dict, provenance: dict, name: str, outtype: str) -> None:
    validate_encoder(tensors, config)
    if config.hidden_activation not in ("gelu", "silu"):
        raise ValueError(f"Unsupported ModernBERT activation: {config.hidden_activation}")
    max_length = meta.get("max_length", 512)
    if not isinstance(max_length, int) or not 0 < max_length <= config.max_position_embeddings:
        raise ValueError("Training max_length must fit the backbone context length")
    pattern = config.global_attn_every_n_layers
    if pattern <= 0:
        raise ValueError("ModernBERT global attention frequency must be positive")
    expected_layers = ["sliding_attention" if layer % pattern else "full_attention"
                       for layer in range(config.num_hidden_layers)]
    if getattr(config, "layer_types", expected_layers) != expected_layers:
        raise ValueError("Unsupported ModernBERT attention layer pattern")
    # Transformers 5 stores these in rope_parameters; Transformers 4 uses attributes.
    rope = getattr(config, "rope_parameters", None) or {}
    global_rope = rope.get("full_attention", {})
    local_rope = rope.get("sliding_attention", {})
    if any(params.get("rope_type", "default") != "default" for params in (global_rope, local_rope)):
        raise ValueError("Scaled ModernBERT rotary embeddings are not supported")
    ftype = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
             "bf16": gguf.LlamaFileType.MOSTLY_BF16}[outtype]
    qtype = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16,
             "bf16": gguf.GGMLQuantizationType.BF16}[outtype]
    writer = gguf.GGUFWriter(outfile, "modern-bert", use_temp_file=True)
    try:
        writer.add_type(gguf.GGUFType.MODEL)
        # The runtime uses this substring to honor [MASK]'s lstrip behavior.
        writer.add_name(f"Wizard Boxer modern-bert {name}")
        writer.add_block_count(config.num_hidden_layers)
        writer.add_context_length(max_length)
        writer.add_embedding_length(config.hidden_size)
        writer.add_embedding_length_out(config.hidden_size)
        writer.add_feed_forward_length(config.intermediate_size)
        writer.add_head_count(config.num_attention_heads)
        writer.add_layer_norm_eps(config.norm_eps)
        writer.add_rope_freq_base(global_rope.get("rope_theta", getattr(config, "global_rope_theta", 160000.0)))
        writer.add_rope_freq_base_swa(local_rope.get("rope_theta", getattr(config, "local_rope_theta", 10000.0)))
        writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
        writer.add_sliding_window(config.local_attention)
        writer.add_sliding_window_pattern(config.global_attn_every_n_layers)
        writer.add_causal_attention(False)
        writer.add_pooling_type(gguf.PoolingType.MEAN)
        writer.add_vocab_size(config.vocab_size)
        writer.add_string("modern-bert.hidden_activation", config.hidden_activation)
        writer.add_file_type(ftype)
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        writer.add_string("wizard_boxer.metadata", json.dumps(meta, sort_keys=True, allow_nan=False))
        writer.add_string("wizard_boxer.export", json.dumps(provenance, sort_keys=True, allow_nan=False))
        writer.add_string("wizard_boxer.output", "mean-embeddings")
        writer.add_bool("wizard_boxer.normalize_embeddings", False)
        write_tokenizer(writer, backbone_dir, tokenizer, config.vocab_size)

        names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MODERN_BERT, config.num_hidden_layers)
        for source, tensor in sorted(tensors.items()):
            target = names.get_name(source, try_suffixes=(".weight", ".bias"))
            if target is None:
                raise ValueError(f"No GGUF tensor mapping for {source}")
            # The runtime expects normalization weights and bias vectors in FP32.
            tensor_type = gguf.GGMLQuantizationType.F32 if tensor.ndim == 1 else qtype
            array = tensor.detach().cpu().float().contiguous().numpy()
            writer.add_tensor(target, gguf.quants.quantize(array, tensor_type), raw_dtype=tensor_type)
            logging.info("%s -> %s (%s)", source, target, tensor_type.name)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
    finally:
        writer.close()
        if writer.temp_file is not None:
            writer.temp_file.close()
