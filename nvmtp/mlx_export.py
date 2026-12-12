"""Scrittura di pesi in formato MLX (affine, come mlx_lm.convert)."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None


# experts.{e}.{up,down}_proj -> switch_mlp.{fc1,fc2}, come mlx_lm nemotron_h.sanitize
EXPERT_RX = re.compile(r"^(.*)\.experts\.(\d+)\.(up_proj|down_proj)\.weight$")
EXPERT_MAP = {"up_proj": "fc1", "down_proj": "fc2"}

# parametri che mlx-lm lascia in float32 (cast_predicate di nemotron_h)
KEEP_F32 = ("e_score_correction_bias", "A_log")

# parametri che non sono pesi di layer quantizzabili
NO_QUANT_RX = re.compile(r"norm|conv1d|(^|\.)gate\.weight$|A_log|router|bias$")



def require_mlx():
    if mx is None:
        sys.exit("Serve MLX: pip install mlx (Apple Silicon) oppure 'mlx[cpu]' su Linux.")


class ShardWriter:
    """Accumula tensori MLX e li salva in shard di dimensione limitata."""

    def __init__(self, out_dir: Path, stem: str = "model", max_bytes: int = 5 << 30):
        self.out_dir = Path(out_dir)
        self.stem = stem
        self.max_bytes = max_bytes
        self.cur: dict = {}
        self.cur_bytes = 0
        self.tmp_files: list[tuple[Path, list[str]]] = []
        self.total = 0
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, name: str, arr):
        mx.eval(arr)
        self.cur[name] = arr
        self.cur_bytes += arr.nbytes
        self.total += arr.nbytes
        if self.cur_bytes >= self.max_bytes:
            self.flush()

    def flush(self):
        if not self.cur:
            return
        p = self.out_dir / f".{self.stem}-part{len(self.tmp_files):05d}.safetensors"
        mx.save_safetensors(str(p), self.cur, metadata={"format": "mlx"})
        self.tmp_files.append((p, list(self.cur)))
        self.cur, self.cur_bytes = {}, 0

    def finish(self) -> list[str]:
        self.flush()
        n = len(self.tmp_files)
        weight_map, names = {}, []
        for i, (p, keys) in enumerate(self.tmp_files):
            fname = (f"{self.stem}.safetensors" if n == 1
                     else f"{self.stem}-{i + 1:05d}-of-{n:05d}.safetensors")
            p.rename(self.out_dir / fname)
            names.append(fname)
            for k in keys:
                weight_map[k] = fname
        index = {"metadata": {"total_size": self.total},
                 "weight_map": dict(sorted(weight_map.items()))}
        (self.out_dir / f"{self.stem}.safetensors.index.json").write_text(
            json.dumps(index, indent=2))
        return names


class Exporter:
    """Converte pesi in tensori MLX (quantizzati o no) e li passa al writer.

    ``quantize_pred(name) -> bool`` decide, dato il nome *finale* del peso,
    se quantizzarlo.
    """

    def __init__(self, writer: ShardWriter, quantize_pred: Callable[[str], bool],
                 bits: int, group_size: int, dtype: str = "bfloat16",
                 stack_experts: bool = True, n_experts: Optional[int] = None):
        self.writer = writer
        self.pred, self.bits, self.gs = quantize_pred, bits, group_size
        self.dtype = getattr(mx, dtype)
        self.stack_experts = stack_experts
        self.n_experts = n_experts
        self.pending: dict[str, dict[int, tuple]] = {}
        self.n_quantized = 0

    def _cast(self, name: str, a):
        if mx.issubdtype(a.dtype, mx.floating):
            return a.astype(mx.float32 if any(k in name for k in KEEP_F32) else self.dtype)
        return a

    def _parts(self, name: str, a):
        if (self.bits < 16 and a.ndim >= 2 and mx.issubdtype(a.dtype, mx.floating)
                and a.shape[-1] % self.gs == 0 and self.pred(name)):
            return mx.quantize(a.astype(self.dtype), group_size=self.gs, bits=self.bits)
        return (self._cast(name, a),)

    def _emit(self, name: str, parts):
        if len(parts) == 1:
            self.writer.add(name, parts[0])
            return
        self.n_quantized += 1
        base = name[: -len(".weight")]
        for suffix, arr in zip(("weight", "scales", "biases"), parts):
            self.writer.add(f"{base}.{suffix}", arr)

    def add(self, name: str, w):
        """Aggiunge un peso (numpy float32 dal checkpoint, o array MLX)."""
        if isinstance(w, np.ndarray):
            if "conv1d.weight" in name and w.ndim == 3 and w.shape[-1] != 1:
                w = np.ascontiguousarray(np.moveaxis(w, 2, 1))
            w = mx.array(w)

        m = EXPERT_RX.match(name) if self.stack_experts else None
        if m:
            prefix, e, proj = m.group(1), int(m.group(2)), m.group(3)
            target = f"{prefix}.switch_mlp.{EXPERT_MAP[proj]}.weight"
            parts = self._parts(target, w)
            mx.eval(parts)
            group = self.pending.setdefault(target, {})
            group[e] = parts
            if self.n_experts and len(group) == self.n_experts:
                self._flush_group(target)
            return
        self._emit(name, self._parts(name, w))

    def _flush_group(self, target: str):
        group = self.pending.pop(target)
        idx = sorted(group)
        if idx != list(range(len(idx))):
            raise ValueError(f"{target}: esperti mancanti, trovati {len(idx)} con buchi")
        n_parts = len(group[idx[0]])
        self._emit(target, [mx.stack([group[i][k] for i in idx]) for k in range(n_parts)])

    def flush_groups(self):
        for target in list(self.pending):
            if self.n_experts:
                print(f"[avviso] {target}: {len(self.pending[target])} esperti "
                      f"invece di {self.n_experts}")
            self._flush_group(target)

    def finish(self):
        self.flush_groups()
        return self.writer.finish()


# ------------------------------------------------------------------ helpers
SKIP_AUX = {"config.json", "hf_quant_config.json"}
AUX_GLOBS = ("*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "*.py")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "special_tokens_map.json", "tokenizer.model")


def copy_aux_files(src: Path, dst: Path) -> list[str]:
    """Copia tokenizer, processor (immagini/video/audio), chat template, ecc."""
    copied = []
    for pat in AUX_GLOBS:
        for f in sorted(src.glob(pat)):
            if (not f.is_file() or f.name in SKIP_AUX
                    or f.name.endswith(".safetensors.index.json")):
                continue
            shutil.copy2(f, dst / f.name)
            copied.append(f.name)
    return copied


def copy_tokenizer(src: Path, dst: Path) -> list[str]:
    copied = []
    for name in TOKENIZER_FILES:
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
            copied.append(name)
    return copied
