"""Genera un checkpoint Nemotron-H minuscolo in formato NVFP4 ModelOpt."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from nvmtp import formats

CONFIG = {
    "architectures": ["NemotronHForCausalLM"],
    "model_type": "nemotron_h",
    "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
    "max_position_embeddings": 512, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 32, "attention_bias": False,
    "mamba_num_heads": 4, "mamba_head_dim": 32, "mamba_proj_bias": False,
    "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 1, "mlp_bias": False,
    "layer_norm_epsilon": 1e-5, "use_bias": False, "use_conv_bias": True,
    "hybrid_override_pattern": "M*E-",
    "moe_intermediate_size": 128, "moe_shared_expert_intermediate_size": 128,
    "moe_latent_size": 64, "n_routed_experts": 4, "n_shared_experts": 1,
    "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1,
    "norm_topk_prob": True, "routed_scaling_factor": 1.0,
    "num_nextn_predict_layers": 1, "mtp_hybrid_override_pattern": "*E",
    "torch_dtype": "bfloat16",
}

_POS_E4M3 = np.unique(formats._E4M3[np.isfinite(formats._E4M3) & (formats._E4M3 > 0)])
_POS_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _nearest(vals, table):
    idx = np.abs(vals[..., None] - table).argmin(-1)
    return table[idx], idx


def _e4m3_byte(v):
    lut = formats._E4M3
    return np.array([np.nanargmin(np.abs(lut - x)) for x in v.ravel()],
                    dtype=np.uint8).reshape(v.shape)


def quant_nvfp4(w: np.ndarray):
    """Restituisce (packed u8, scale e4m3 u8, global f32, dequantizzato esatto)."""
    out, inn = w.shape
    blocks = w.reshape(out, inn // 16, 16)
    g = np.float32(np.abs(w).max() / (6.0 * 448.0))
    bscale = np.abs(blocks).max(-1) / 6.0 / g
    bscale_q, _ = _nearest(np.maximum(bscale, _POS_E4M3[0]), _POS_E4M3)
    sbytes = _e4m3_byte(bscale_q)
    eff = (formats._E4M3[sbytes] * g)[..., None]
    mag, code = _nearest(np.abs(blocks) / eff, _POS_E2M1)
    code = code.astype(np.uint8) | np.where(blocks < 0, 8, 0).astype(np.uint8)
    code = code.reshape(out, inn)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    deq = formats.dequant_nvfp4(packed, sbytes, float(g))
    return packed, sbytes, g, deq


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]):
    header, blobs, off = {}, [], 0
    for name, (dt, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape),
                        "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


VL_CONFIG = {
    "model_type": "nemotron_h_omni",
    "architectures": ["NemotronH_Nano_Omni_Reasoning_V3"],
    "vision_config": {"model_type": "radio", "hidden_size": 64, "num_attention_heads": 4,
                      "num_hidden_layers": 1, "intermediate_size": 128,
                      "image_size": 32, "patch_size": 16, "max_resolution": 64},
    "vit_hidden_size": 64, "projector_hidden_size": 128, "downsample_ratio": 0.5,
    "img_context_token_id": 250, "torch_dtype": "bfloat16",
}


def _unstack(k: str, a: np.ndarray, out: dict):
    """switch_mlp.fc1/fc2 [E, ...] -> experts.N.up_proj/down_proj (layout HF)."""
    if ".switch_mlp." in k:
        pre, rest = k.split(".switch_mlp.")
        proj = {"fc1": "up_proj", "fc2": "down_proj"}[rest.split(".")[0]]
        for e in range(a.shape[0]):
            out[f"{pre}.experts.{e}.{proj}.weight"] = a[e]
    elif "conv1d.weight" in k:
        out[k] = np.moveaxis(a, 1, 2)  # mlx [C,K,1] -> HF [C,1,K]
    else:
        out[k] = a


def hf_weights_from_mlx(model, prefix: str = "") -> dict[str, np.ndarray]:
    """Pesi di un modello MLX rinominati come nel checkpoint HF."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    out = {}
    for k, v in tree_flatten(model.parameters()):
        k = re.sub(r"^mlp1\.layers\.(\d+)\.", r"mlp1.\1.", k)
        _unstack(prefix + k, np.array(v.astype(mx.float32)), out)
    return out


def is_nvfp4_target(name: str) -> bool:
    return (name.endswith(".weight") and name.startswith(("backbone.", "lm_head", "mtp."))
            and any(t in name for t in ("proj.weight", "lm_head.weight"))
            and "o_proj" not in name)


def write_tokenizer(path: Path):
    """Tokenizer fast minuscolo (tokenizers + transformers), salvato in ``path``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(250)}
    vocab.update({"<unk>": 250, "<s>": 251, "</s>": 252})
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>",
                                   bos_token="<s>", eos_token="</s>")
    path.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(path))


def build(path: Path, vl: bool = False, seed: int = 0, tokenizer_dir: str | None = ""):
    """``tokenizer_dir``: "" = nella radice, "llm" = in una sottocartella, None = nessuno."""
    """Crea il checkpoint NVFP4 e restituisce i pesi HF dequantizzati esatti.

    Le chiavi del dizionario restituito sono senza prefisso ``language_model.``.
    Con ``vl=True`` crea un nemotron_h_omni (LM + RADIO + proiettore mlp1).
    """
    import mlx.core as mx
    from mlx_vlm.utils import get_model_and_args

    from nvmtp.targets import text_target

    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    if vl:
        cfg_full = dict(VL_CONFIG, text_config=dict(CONFIG))
        arch, _ = get_model_and_args(cfg_full)
        model = arch.Model(arch.ModelConfig.from_dict(cfg_full))
        ref = hf_weights_from_mlx(model)
        ref = {k.removeprefix("language_model."): v for k, v in ref.items()}
    else:
        cfg_full = dict(CONFIG)
        ref = hf_weights_from_mlx(text_target(dict(CONFIG), 64).model)
    # drafter MTP con la struttura attesa da mlx-vlm (nemotron_h_mtp)
    darch, _ = get_model_and_args({"model_type": "nemotron_h_mtp"})
    drafter = darch.Model(darch.ModelConfig.from_dict(
        {"model_type": "nemotron_h_mtp", "text_config": dict(CONFIG)}))
    ref.update(hf_weights_from_mlx(drafter, prefix="mtp."))
    for k in ref:
        if k.endswith("mixer.gate.weight") or "e_score_correction_bias" in k:
            ref[k] = rng.normal(0, 0.1, ref[k].shape).astype(np.float32)
        elif k.endswith("eh_proj.weight") or k.startswith("mtp.") and "proj" in k:
            ref[k] = rng.normal(0, 0.05, ref[k].shape).astype(np.float32)
        elif k.startswith(("vision_model", "mlp1")) and ref[k].ndim >= 2:
            ref[k] = rng.normal(0, 0.05, ref[k].shape).astype(np.float32)

    lm = "language_model." if vl else ""
    is_lm = lambda k: k.startswith(("backbone.", "lm_head", "mtp."))  # noqa: E731
    tensors, exact = {}, {}
    for k, w in ref.items():
        full = (lm + k) if is_lm(k) else k
        if is_nvfp4_target(k):
            packed, sb, g, deq = quant_nvfp4(w)
            base = full[: -len(".weight")]
            tensors[full] = ("U8", packed)
            tensors[f"{base}.weight_scale"] = ("F8_E4M3", sb)
            tensors[f"{base}.weight_scale_2"] = ("F32", np.array(g, dtype=np.float32))
            tensors[f"{base}.input_scale"] = ("F32", np.array(1.0, dtype=np.float32))
            exact[k] = deq
        elif k.endswith("o_proj.weight") and k.startswith("backbone."):
            s = np.float32(np.abs(w).max() / 448.0)
            qb = _e4m3_byte(w / s)
            base = full[: -len(".weight")]
            tensors[full] = ("F8_E4M3", qb)
            tensors[f"{base}.weight_scale"] = ("F32", np.array(s, dtype=np.float32))
            exact[k] = formats._E4M3[qb] * s
        elif "A_log" in k or "e_score_correction_bias" in k:
            tensors[full] = ("F32", w)
            exact[k] = w
        else:
            bits = f32_to_bf16_bits(w)
            tensors[full] = ("BF16", bits)
            exact[k] = formats.bf16_to_f32(bits)
    if vl:  # buffer che il checkpoint PyTorch contiene e mlx-vlm scarta
        tensors["vision_model.radio_model.summary_idxs"] = ("I64", np.array([0, 1]))

    path.mkdir(parents=True, exist_ok=True)
    names = list(tensors)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half],
              "model-00002-of-00002.safetensors": names[half:]}
    wm = {}
    for fname, keys in shards.items():
        write_safetensors(path / fname, {k: tensors[k] for k in keys})
        wm.update({k: fname for k in keys})
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

    cfg = dict(cfg_full)
    cfg["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "hf_quant_config.json").write_text(json.dumps(
        {"producer": {"name": "modelopt"},
         "quantization": {"quant_algo": "NVFP4", "group_size": 16,
                          "kv_cache_quant_algo": None}}))
    if tokenizer_dir is not None:
        write_tokenizer(path / tokenizer_dir if tokenizer_dir else path)
    (path / "preprocessor_config.json").write_text('{"image_size": 32}')
    return exact
