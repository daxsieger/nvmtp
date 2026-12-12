"""Modelli MLX di destinazione: istanziati in modo lazy (senza allocare i pesi)
solo per sapere quali layer quantizzare e quali nomi/forme si aspetta il loader.

* testo  (``nemotron_h``)       -> mlx-lm
* VLM    (``nemotron_h_omni``)  -> mlx-vlm (encoder visivo + proiettore + LM)
* MTP    (``nemotron_h_mtp``)   -> drafter di mlx-vlm per lo speculative decoding
"""

from __future__ import annotations

import mlx.nn as nn
from mlx.utils import tree_flatten


class Target:
    def __init__(self, model, group_size: int, skip=lambda p: False, sanitizers=()):
        self.model = model
        self.group_size = group_size
        self.skip = skip
        self.sanitizers = sanitizers  # funzioni dict->dict applicate ai tensori non in streaming

    def quantizable(self) -> set[str]:
        pred = getattr(self.model, "quant_predicate", None)
        out = set()
        for path, m in tree_flatten(self.model.leaf_modules(), is_leaf=nn.Module.is_module):
            if not hasattr(m, "to_quantized") or not hasattr(m, "weight"):
                continue
            if m.weight.shape[-1] % self.group_size != 0 or self.skip(path):
                continue
            if pred is not None and not pred(path, m):
                continue
            out.add(path)
        return out

    def expected(self) -> dict[str, tuple]:
        return {k: tuple(v.shape) for k, v in tree_flatten(self.model.parameters())}

    def sanitize(self, weights: dict) -> dict:
        for fn in self.sanitizers:
            weights = fn(weights)
        return weights


class TargetError(RuntimeError):
    pass


def _die(what, e):
    raise TargetError(
        f"Non riesco a costruire il modello {what} ({type(e).__name__}: {e}).\n"
        "Aggiorna le librerie:  ./nvmtp.sh setup   (oppure pip install -U mlx-lm mlx-vlm)")


def text_target(config: dict, group_size: int) -> Target:
    try:
        from mlx_lm.utils import _get_classes

        model_cls, args_cls = _get_classes(config)
        model = model_cls(args_cls.from_dict(config))
    except Exception as e:
        _die("mlx-lm", e)
    return Target(model, group_size)


def vlm_target(config: dict, group_size: int) -> Target:
    try:
        from mlx_vlm.utils import get_model_and_args, sanitize_weights, skip_multimodal_module

        arch, _ = get_model_and_args(config)
        mcfg = arch.ModelConfig.from_dict(config)
        model = arch.Model(mcfg)
    except Exception as e:
        _die("mlx-vlm", e)

    # stessa sequenza di mlx_vlm.utils.load_model, sui tensori non-LM
    sanitizers = [lambda w: sanitize_weights(model, w)]
    vm = getattr(arch, "VisionModel", None)
    if vm is not None and hasattr(mcfg, "vision_config"):
        sanitizers.append(lambda w: sanitize_weights(vm, w, mcfg.vision_config))
    return Target(model, group_size, skip=skip_multimodal_module, sanitizers=sanitizers)


def mtp_target(draft_config: dict, group_size: int) -> Target:
    try:
        from mlx_vlm.utils import get_model_and_args

        arch, _ = get_model_and_args(draft_config)
        model = arch.Model(arch.ModelConfig.from_dict(draft_config))
    except Exception as e:
        _die("drafter MTP (mlx-vlm)", e)
    # il router (mixer.gate) resta in precisione piena, come in mlx-vlm
    return Target(model, group_size, skip=lambda p: p.endswith(".mixer.gate"))
