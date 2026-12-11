"""CLI: nvmtp inspect | extract-mtp | convert"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

from . import __version__
from .checkpoint import DEFAULT_MTP_PATTERN, Checkpoint

META_FILES = ["config.json", "hf_quant_config.json", "*.safetensors.index.json",
              "tokenizer*", "special_tokens_map.json", "generation_config.json",
              "chat_template*", "*.jinja"]


# ----------------------------------------------------------------- download
def resolve_model(src: str, mtp_only: bool, mtp_pattern: str) -> Path:
    """Percorso locale oppure repo Hugging Face (scaricato con huggingface_hub).

    Con ``mtp_only`` scarica solo gli shard che contengono tensori MTP.
    """
    p = Path(src).expanduser()
    if p.exists():
        return p
    if src.startswith(("/", ".", "~")) or src.count("/") != 1:
        sys.exit(f"Cartella del modello non trovata: {src}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit(f"'{src}' non è una cartella. Per scaricare da HF: pip install huggingface_hub")

    print(f"[hf] scarico i metadati di {src} ...")
    local = Path(snapshot_download(src, allow_patterns=META_FILES))
    patterns = list(META_FILES)
    index = next(local.glob("*.safetensors.index.json"), None)
    if mtp_only and index is not None:
        wm = json.loads(index.read_text())["weight_map"]
        rx = re.compile(mtp_pattern)
        shards = sorted({f for k, f in wm.items() if rx.search(k)})
        if not shards:
            sys.exit("Nessun tensore MTP nell'indice: controlla --mtp-pattern con 'nvmtp inspect'.")
        print(f"[hf] tensori MTP in {len(shards)} shard su {len(set(wm.values()))}: {shards}")
        patterns += shards
    else:
        patterns.append("*.safetensors")
    return Path(snapshot_download(src, allow_patterns=patterns))


def _fmt_bytes(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


# ---------------------------------------------------------------- inspect
def cmd_inspect(a):
    path = resolve_model(a.model, mtp_only=True, mtp_pattern=a.mtp_pattern)
    ck = Checkpoint(path, a.lm_prefix)
    print(json.dumps(ck.summary(), indent=2))
    names = ck.mtp_names(a.mtp_pattern)
    print(f"\nTensori MTP ({len(names)}), pattern {a.mtp_pattern!r}:")
    for n in sorted(names):
        print(f"  {n:80s} {ck.storage_format(n):7s} {list(ck.shape(n))}")
    if a.list_all:
        print("\nTutti i tensori:")
        for n in sorted(ck.logical_names()):
            print(f"  {n:80s} {ck.storage_format(n):7s} {list(ck.shape(n))}")
    if not names:
        print("\n[!] nessun tensore MTP trovato. Usa --list-all e imposta --mtp-pattern.")


# ------------------------------------------------------------------- MTP
def mtp_quant_pred(name, shape):
    from .mlx_export import NO_QUANT_RX
    return name.endswith(".weight") and not NO_QUANT_RX.search(name)


def export_mtp(ck: Checkpoint, out: Path, bits: int, group_size: int,
               mtp_pattern: str, stack_experts: bool, model_path: str) -> dict:
    from .mlx_export import Exporter, ShardWriter

    names = ck.mtp_names(mtp_pattern)
    if not names:
        sys.exit("Nessun tensore MTP trovato: usa 'nvmtp inspect --list-all' e --mtp-pattern.")
    writer = ShardWriter(out, stem="mtp")
    ex = Exporter(ck, writer, mtp_quant_pred, bits, group_size,
                  stack_experts=stack_experts,
                  n_experts=ck.config.get("n_routed_experts"))
    t = time.time()
    for i, n in enumerate(ck.iter_by_file(names), 1):
        ex.add(n)
        if i % 50 == 0 or i == len(names):
            print(f"  [mtp] {i}/{len(names)} tensori")
    files = ex.finish()
    quant = ({"group_size": group_size, "bits": bits, "mode": "affine"}
             if bits < 16 else None)
    meta = {
        "nvmtp_version": __version__,
        "source_model": model_path,
        "source_quant_algo": ck.quant.get("quant_algo"),
        "lm_prefix_stripped": ck.prefix,
        "mtp_pattern": mtp_pattern,
        "mtp_config": ck.mtp_config(),
        "quantization": quant,
        "stacked_experts": stack_experts,
        "files": files,
        "tensors": dict(sorted(ex.records.items())),
        "base_config": ck.config,
    }
    (out / "mtp_config.json").write_text(json.dumps(meta, indent=2))
    print(f"  [mtp] {len(names)} tensori -> {files} ({_fmt_bytes(writer.total)}) "
          f"in {time.time() - t:.0f}s")
    return meta


def cmd_extract_mtp(a):
    from .mlx_export import copy_tokenizer, require_mlx

    require_mlx()
    path = resolve_model(a.model, mtp_only=True, mtp_pattern=a.mtp_pattern)
    ck = Checkpoint(path, a.lm_prefix)
    out = Path(a.output)
    print(f"Estraggo le teste MTP da {path} -> {out}")
    export_mtp(ck, out, a.bits, a.group_size, a.mtp_pattern,
               not a.no_stack_experts, a.model)
    copy_tokenizer(path, out)
    print("Fatto.")


# ---------------------------------------------------------------- convert
def mlx_config(ck: Checkpoint, bits: int, group_size: int) -> dict:
    cfg = copy.deepcopy(ck.config)
    cfg.pop("quantization_config", None)
    cfg.setdefault("model_type", "nemotron_h")
    if bits < 16:
        q = {"group_size": group_size, "bits": bits, "mode": "affine"}
        cfg["quantization"] = q
        cfg["quantization_config"] = dict(q)
    return cfg


def cmd_convert(a):
    from .mlx_export import (Exporter, ShardWriter, copy_tokenizer,
                             expected_params, mlx_model_for, quantizable_paths,
                             require_mlx)

    require_mlx()
    path = resolve_model(a.model, mtp_only=False, mtp_pattern=a.mtp_pattern)
    ck = Checkpoint(path, a.lm_prefix)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(ck.summary(), indent=2))

    cfg = mlx_config(ck, a.bits, a.group_size)
    plain = {k: v for k, v in cfg.items() if k not in ("quantization", "quantization_config")}
    try:
        model = mlx_model_for(plain)
    except Exception as e:
        sys.exit(f"mlx-lm non riesce a costruire il modello ({e}). "
                 "Aggiorna mlx-lm: pip install -U mlx-lm")
    qpaths = quantizable_paths(model, a.group_size)
    expected = expected_params(model)

    def pred(name, shape):
        return name.endswith(".weight") and name[: -len(".weight")] in qpaths

    mtp_rx = re.compile(a.mtp_pattern)
    names = [n for n in ck.logical_names() if not mtp_rx.search(n)]
    writer = ShardWriter(out, stem="model", max_bytes=int(a.shard_size_gb * (1 << 30)))
    ex = Exporter(ck, writer, pred, a.bits, a.group_size,
                  n_experts=cfg.get("n_routed_experts"))
    t = time.time()
    for i, n in enumerate(ck.iter_by_file(names), 1):
        ex.add(n)
        if i % 200 == 0 or i == len(names):
            el = time.time() - t
            print(f"  [modello] {i}/{len(names)} tensori, {_fmt_bytes(writer.total)}, {el:.0f}s")
    files = ex.finish()

    # verifica: i nomi prodotti devono essere esattamente quelli attesi da mlx-lm
    produced = set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"])
    base = {re.sub(r"\.(scales|biases)$", ".weight", k) for k in produced}
    missing = sorted(set(expected) - base)
    extra = sorted(base - set(expected))
    if missing or extra:
        print(f"[!] mismatch con mlx-lm: {len(missing)} mancanti, {len(extra)} in più")
        for k in missing[:20]:
            print("    mancante:", k)
        for k in extra[:20]:
            print("    in più:  ", k)
        if not a.ignore_mismatch:
            sys.exit("Conversione non coerente con mlx-lm (usa --ignore-mismatch per forzare).")
    else:
        print(f"  [ok] {len(expected)} parametri coerenti con mlx-lm")

    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    copy_tokenizer(path, out)

    if not a.no_mtp and ck.mtp_names(a.mtp_pattern):
        export_mtp(ck, out, a.mtp_bits, a.group_size, a.mtp_pattern, True, a.model)
    elif not a.no_mtp:
        print("[!] nessun tensore MTP trovato nel checkpoint: salto l'estrazione MTP.")
    print(f"Fatto: {out} ({len(files)} shard) in {time.time() - t:.0f}s")


# ------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="nvmtp",
        description="Estrae le teste MTP da Nemotron-H NVFP4 e converte in MLX.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("model", help="cartella locale o repo Hugging Face")
        p.add_argument("--mtp-pattern", default=DEFAULT_MTP_PATTERN,
                       help="regex sui nomi dei tensori MTP (default: %(default)s)")
        p.add_argument("--lm-prefix", default="auto",
                       help="prefisso del language model da togliere (modelli VL); "
                            "'auto' lo ricava da backbone.embeddings.weight")

    p = sub.add_parser("inspect", help="mostra formato, config e tensori MTP")
    common(p)
    p.add_argument("--list-all", action="store_true", help="elenca tutti i tensori")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("extract-mtp", help="estrae solo le teste MTP in MLX")
    common(p)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--bits", type=int, default=4, choices=[4, 8, 16],
                   help="16 = nessuna quantizzazione (bf16)")
    p.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    p.add_argument("--no-stack-experts", action="store_true",
                   help="non impilare experts.N.* in switch_mlp.fc1/fc2")
    p.set_defaults(fn=cmd_extract_mtp)

    p = sub.add_parser("convert", help="converte tutto il modello in MLX (+ MTP a parte)")
    common(p)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    p.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    p.add_argument("--mtp-bits", type=int, default=4, choices=[4, 8, 16])
    p.add_argument("--no-mtp", action="store_true", help="non esportare le teste MTP")
    p.add_argument("--shard-size-gb", type=float, default=5.0)
    p.add_argument("--ignore-mismatch", action="store_true")
    p.set_defaults(fn=cmd_convert)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
