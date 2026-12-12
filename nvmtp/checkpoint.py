"""Accesso a un checkpoint HF (anche NVFP4 ModelOpt) come insieme di pesi logici."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from . import formats
from .st import SafetensorsFile, TensorInfo

# Tensori ausiliari della quantizzazione: non sono pesi del modello.
_AUX_SUFFIXES = (
    ".weight_scale", ".weight_scale_2", ".weight_scale_inv", ".input_scale",
    ".k_scale", ".v_scale", ".q_scale", ".prob_scale", "_amax",
    ".weight_global_scale", ".input_global_scale",
)

EMBED_KEY = "backbone.embeddings.weight"

DEFAULT_MTP_PATTERN = r"(^|\.)(mtp|nextn)([._]|$)|(^|\.)mtp_"


class Checkpoint:
    def __init__(self, path: str | Path, lm_prefix: str | None = "auto"):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"cartella del modello non trovata: {self.path}")
        files = sorted(self.path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"nessun file .safetensors in {self.path}")
        self.files = [SafetensorsFile(f) for f in files]
        self.tensors: dict[str, tuple[SafetensorsFile, TensorInfo]] = {}
        for sf in self.files:
            for name, info in sf.tensors.items():
                self.tensors[name] = (sf, info)

        self.full_config = self._read_json("config.json") or {}
        self.config = self._text_config(self.full_config)
        self.quant = self._quant_config()
        self.lm_prefix = self._detect_prefix() if lm_prefix == "auto" else (lm_prefix or "")
        # prefisso tolto dai nomi logici (per i VLM si può azzerare per tenere tutto)
        self.prefix = self.lm_prefix

    @property
    def is_vl(self) -> bool:
        """Modello multimodale: ha un vision_config non vuoto (come lo rileva oMLX)."""
        return bool(self.full_config.get("vision_config"))

    # ------------------------------------------------------------------ config
    def _read_json(self, name):
        p = self.path / name
        return json.loads(p.read_text()) if p.exists() else None

    @staticmethod
    def _text_config(cfg: dict) -> dict:
        """Per i modelli VL la parte linguistica sta in un sotto-config."""
        if "hybrid_override_pattern" in cfg or "layers_block_type" in cfg:
            return cfg
        for key in ("text_config", "llm_config", "language_config"):
            sub = cfg.get(key)
            if isinstance(sub, dict) and (
                "hybrid_override_pattern" in sub or "layers_block_type" in sub
                or sub.get("model_type") == "nemotron_h"
            ):
                return sub
        return cfg

    def _quant_config(self) -> dict:
        q = self._read_json("hf_quant_config.json")
        if q:
            return q.get("quantization", q)
        return self.full_config.get("quantization_config") or {}

    def _detect_prefix(self) -> str:
        names = list(self.tensors)
        # download parziale (solo shard MTP): i nomi completi stanno nell'indice
        for idx in self.path.glob("*.safetensors.index.json"):
            names += list(json.loads(idx.read_text()).get("weight_map", {}))
        for name in names:
            if name.endswith(EMBED_KEY):
                return name[: -len(EMBED_KEY)]
        return ""

    # ------------------------------------------------------------- pesi logici
    @staticmethod
    def is_aux(name: str) -> bool:
        return name.endswith(_AUX_SUFFIXES)

    def logical_names(self) -> list[str]:
        """Nomi dei pesi (senza tensori di scala), col prefisso LM rimosso.

        Con un prefisso LM (modelli VL) i tensori fuori dal language model
        (encoder visivo, proiettore) vengono esclusi.
        """
        out = []
        for name in self.tensors:
            if self.is_aux(name) or not name.startswith(self.prefix):
                continue
            out.append(name[len(self.prefix):])
        return out

    def storage_format(self, name: str) -> str:
        full = self.prefix + name
        _, info = self.tensors[full]
        base = full[: -len(".weight")] if full.endswith(".weight") else None
        if base and f"{base}.weight_scale_2" in self.tensors and info.dtype == "U8":
            return "nvfp4"
        if info.dtype == "F8_E4M3":
            return "fp8"
        return info.dtype.lower()

    def shape(self, name: str) -> tuple[int, ...]:
        _, info = self.tensors[self.prefix + name]
        if self.storage_format(name) == "nvfp4":
            return info.shape[:-1] + (info.shape[-1] * 2,)
        return info.shape

    def _raw(self, full: str) -> np.ndarray:
        sf, info = self.tensors[full]
        return sf.raw(full), info.dtype

    def load(self, name: str) -> np.ndarray:
        """Carica il peso dequantizzato in float32."""
        full = self.prefix + name
        fmt = self.storage_format(name)
        raw, dt = self._raw(full)
        base = full[: -len(".weight")] if full.endswith(".weight") else full
        if fmt == "nvfp4":
            scale, sdt = self._raw(f"{base}.weight_scale")
            if sdt != "F8_E4M3":
                raise ValueError(f"{full}: weight_scale atteso FP8 E4M3, trovato {sdt}")
            g, gdt = self._raw(f"{base}.weight_scale_2")
            g = float(formats.to_f32(np.asarray(g), gdt).reshape(-1)[0])
            block = int(self.quant.get("group_size", formats.NVFP4_BLOCK))
            return formats.dequant_nvfp4(raw, scale, g, block)
        if fmt == "fp8":
            w = formats.e4m3_to_f32(raw)
            for sname in (f"{base}.weight_scale", f"{base}.weight_scale_inv"):
                if sname in self.tensors:
                    s, sdt = self._raw(sname)
                    return formats.dequant_fp8(w, formats.to_f32(np.asarray(s), sdt))
            return w
        if dt in ("BF16", "F16", "F32", "F64"):
            return formats.to_f32(raw, dt)
        return np.array(raw)  # interi: copia così com'è

    # ------------------------------------------------------------------- MTP
    def mtp_names(self, pattern: str = DEFAULT_MTP_PATTERN) -> list[str]:
        rx = re.compile(pattern)
        return [n for n in self.logical_names() if rx.search(n)]

    def mtp_config(self) -> dict:
        """Chiavi del config che descrivono le teste MTP."""
        rx = re.compile(r"mtp|nextn|speculative", re.I)
        return {k: v for k, v in self.config.items() if rx.search(k)}

    def summary(self) -> dict:
        names = self.logical_names()
        fmts = Counter(self.storage_format(n) for n in names)
        return {
            "path": str(self.path),
            "files": len(self.files),
            "lm_prefix": self.lm_prefix,
            "model_type": self.full_config.get("model_type"),
            "text_model_type": self.config.get("model_type"),
            "vision_language": self.is_vl,
            "num_hidden_layers": self.config.get("num_hidden_layers"),
            "quant_algo": self.quant.get("quant_algo") or self.quant.get("quant_method"),
            "tensors": len(names),
            "formats": dict(fmts),
            "mtp_config": self.mtp_config(),
        }

    def iter_by_file(self, names: list[str]) -> Iterator[str]:
        """Itera nell'ordine dei file, per leggere ogni shard in sequenza."""
        order = {sf.path: i for i, sf in enumerate(self.files)}
        yield from sorted(
            names,
            key=lambda n: (order[self.tensors[self.prefix + n][0].path],
                           self.tensors[self.prefix + n][1].start),
        )
