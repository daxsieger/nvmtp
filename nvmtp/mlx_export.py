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

from .checkpoint import Checkpoint

# experts.{e}.{up,down}_proj -> switch_mlp.{fc1,fc2}, come mlx_lm nemotron_h.sanitize
EXPERT_RX = re.compile(r"^(.*)\.experts\.(\d+)\.(up_proj|down_proj)\.weight$")
EXPERT_MAP = {"up_proj": "fc1", "down_proj": "fc2"}

# parametri che mlx-lm lascia in float32 (cast_predicate di nemotron_h)
KEEP_F32 = ("e_score_correction_bias", "A_log")

# parametri che non sono pesi di layer quantizzabili
NO_QUANT_RX = re.compile(r"norm|conv1d|(^|\.)gate\.weight$|A_log|router|bias$")

TOKENIZER_GLOBS = (
    "tokenizer*", "special_tokens_map.json", "generation_config.json",
    "chat_template*", "*.jinja", "*.tiktoken", "tokenizer.model",
    "added_tokens.json", "vocab*", "merges.txt",
)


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
    """Converte pesi logici del checkpoint in tensori MLX (quantizzati o no).

    ``quantize_pred(name, shape) -> bool`` decide, dato il nome *finale* del
    peso, se quantizzarlo.
    """

    def __init__(self, ckpt: Checkpoint, writer: ShardWriter,
                 quantize_pred: Callable[[str, tuple], bool],
                 bits: int, group_size: int,
                 dtype: str = "bfloat16", stack_experts: bool = True,
                 n_experts: Optional[int] = None,
                 rename: Callable[[str], str] = lambda n: n,
                 log=print):
        self.ckpt, self.writer = ckpt, writer
        self.pred, self.bits, self.gs = quantize_pred, bits, group_size
        self.dtype = getattr(mx, dtype)
        self.stack_experts = stack_experts
        self.n_experts = n_experts
        self.rename = rename
        self.log = log
        self.pending: dict[str, dict[int, tuple]] = {}
        self.records: dict[str, dict] = {}

    # --------------------------------------------------------------------
    def _to_mx(self, name: str, w: np.ndarray):
        a = mx.array(w)
        if np.issubdtype(w.dtype, np.floating):
            a = a.astype(mx.float32 if any(k in name for k in KEEP_F32) else self.dtype)
        return a

    def _quantize(self, a):
        return mx.quantize(a.astype(self.dtype), group_size=self.gs, bits=self.bits)

    def _emit(self, name: str, parts):
        if len(parts) == 1:
            self.writer.add(name, parts[0])
        else:
            base = name[: -len(".weight")]
            for suffix, arr in zip(("weight", "scales", "biases"), parts):
                self.writer.add(f"{base}.{suffix}", arr)

    def _parts(self, name: str, w: np.ndarray):
        if (self.bits < 16 and w.ndim >= 2 and np.issubdtype(w.dtype, np.floating)
                and w.shape[-1] % self.gs == 0 and self.pred(name, w.shape)):
            return self._quantize(mx.array(w))
        return (self._to_mx(name, w),)

    # --------------------------------------------------------------------
    def add(self, src: str):
        w = self.ckpt.load(src)
        fmt = self.ckpt.storage_format(src)
        name = self.rename(src)
        if "conv1d.weight" in name and w.ndim == 3 and w.shape[-1] != 1:
            w = np.ascontiguousarray(np.moveaxis(w, 2, 1))

        m = EXPERT_RX.match(name) if self.stack_experts else None
        if m:
            prefix, e, proj = m.group(1), int(m.group(2)), m.group(3)
            target = f"{prefix}.switch_mlp.{EXPERT_MAP[proj]}.weight"
            q = self._parts(target, w)
            group = self.pending.setdefault(target, {})
            group[e] = q
            self.records[target] = {"source": f"{prefix}.experts.*.{proj}.weight",
                                    "source_format": fmt,
                                    "expert_shape": list(w.shape)}
            if self.n_experts and len(group) == self.n_experts:
                self._flush_group(target)
            return

        parts = self._parts(name, w)
        self._emit(name, parts)
        self.records[name] = {"source": src, "source_format": fmt,
                              "shape": list(w.shape),
                              "quantized": len(parts) == 3}

    def _flush_group(self, target: str):
        group = self.pending.pop(target)
        idx = sorted(group)
        if idx != list(range(len(idx))):
            raise ValueError(f"{target}: esperti mancanti, trovati {len(idx)} con buchi")
        parts = [mx.stack([group[i][k] for i in idx]) for k in range(len(group[idx[0]]))]
        self._emit(target, parts)
        rec = self.records[target]
        rec["shape"] = [len(idx)] + rec.pop("expert_shape")
        rec["quantized"] = len(parts) == 3
        rec["experts"] = len(idx)

    def finish(self):
        for target in list(self.pending):
            if self.n_experts:
                self.log(f"[avviso] {target}: {len(self.pending[target])} esperti "
                         f"invece di {self.n_experts}")
            self._flush_group(target)
        return self.writer.finish()


# ------------------------------------------------------------------ helpers
def copy_tokenizer(src: Path, dst: Path):
    copied = []
    for pat in TOKENIZER_GLOBS:
        for f in src.glob(pat):
            if f.is_file() and not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
                copied.append(f.name)
    return copied


def mlx_model_for(config: dict):
    """Istanzia (in modo lazy, senza allocare memoria) il modello mlx-lm."""
    from mlx_lm.utils import _get_classes

    model_cls, args_cls = _get_classes(config)
    return model_cls(args_cls.from_dict(config))


def quantizable_paths(model, group_size: int) -> set[str]:
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    pred = getattr(model, "quant_predicate", None)
    out = set()
    for path, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if not hasattr(m, "to_quantized"):
            continue
        if m.weight.shape[-1] % group_size != 0:
            continue
        if pred is not None and not pred(path, m):
            continue
        out.add(path)
    return out


def expected_params(model) -> dict[str, tuple]:
    from mlx.utils import tree_flatten

    return {k: tuple(v.shape) for k, v in tree_flatten(model.parameters())}
