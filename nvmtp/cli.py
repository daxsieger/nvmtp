"""CLI: nvmtp inspect | extract-mtp | convert | fix-tokenizer"""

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

# metadati, tokenizer e processor (anche in sottocartelle: in fnmatch "*" include "/")
META_FILES = ["*.json", "*tokenizer*", "*.jinja", "*.tiktoken", "*.model",
              "merges.txt", "vocab.txt", "*.py"]


# ----------------------------------------------------------------- download
def resolve_model(src: str, mtp_only: bool, mtp_pattern: str, weights: bool = True) -> Path:
    """Percorso locale oppure repo Hugging Face (scaricato con huggingface_hub).

    Con ``mtp_only`` scarica solo gli shard che contengono tensori MTP; con
    ``weights=False`` solo metadati e tokenizer.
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
    if not weights:
        return local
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
        ck.prefix = ""
        print("\nTutti i tensori:")
        for n in sorted(ck.logical_names()):
            print(f"  {n:80s} {ck.storage_format(n):7s} {list(ck.shape(n))}")
    if not names:
        print("\n[!] nessun tensore MTP trovato. Usa --list-all e imposta --mtp-pattern.")
    from .tokenizer import tokenizer_files
    print(f"\nFile del tokenizer: {', '.join(tokenizer_files(path)) or 'nessuno'}")


def _guess_hf_repo(path: Path) -> str | None:
    """.../<org>/<nome> (es. ~/.omlx/Models/nvidia/NVIDIA-...) -> "<org>/<nome>"."""
    parts = Path(path).resolve().parts
    if len(parts) < 2:
        return None
    org, name = parts[-2], parts[-1]
    if re.fullmatch(r"[A-Za-z0-9][\w.-]*", org) and re.fullmatch(r"[A-Za-z0-9][\w.-]*", name):
        return f"{org}/{name}"
    return None


def tokenizer_source(model: str, model_path: Path, tokenizer_from: str | None) -> Path | None:
    """Da dove prendere il tokenizer: --tokenizer-from, il modello stesso o il repo HF."""
    from .tokenizer import has_tokenizer

    if tokenizer_from:
        return resolve_model(tokenizer_from, False, DEFAULT_MTP_PATTERN, weights=False)
    if has_tokenizer(model_path):
        return model_path
    print(f"[!] nella cartella del modello {model_path} non ci sono file del tokenizer "
          "(tokenizer.json / tokenizer_config.json): la copia locale è incompleta.")
    repo = None if not Path(model).expanduser().exists() else _guess_hf_repo(model_path)
    if repo is None:
        return model_path
    print(f"    provo a scaricare solo il tokenizer da Hugging Face: {repo}")
    try:
        return resolve_model(repo, False, DEFAULT_MTP_PATTERN, weights=False)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(f"    download non riuscito ({e}). Indica la fonte con --tokenizer-from "
              "<repo HF o cartella>; per i repo con accesso riservato serve HF_TOKEN.")
        return None


def cmd_fix_tokenizer(a):
    from .tokenizer import ensure_tokenizer

    out = Path(a.output)
    if not (out / "config.json").is_file():
        sys.exit(f"{out} non sembra una cartella convertita (manca config.json)")
    path = resolve_model(a.model, mtp_only=False, mtp_pattern=a.mtp_pattern, weights=False)
    src = tokenizer_source(a.model, path, a.tokenizer_from)
    if src is None:
        sys.exit(1)
    print(f"Sistemo il tokenizer di {out} usando {src}")
    if not ensure_tokenizer(src, out):
        sys.exit(1)
    print("Fatto. In oMLX ricarica il modello.")


# ----------------------------------------------------------------- common
def _plain(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items()
            if k not in ("quantization", "quantization_config")}


def _quant(bits: int, group_size: int):
    return {"group_size": group_size, "bits": bits, "mode": "affine"} if bits < 16 else None


def _with_quant(cfg: dict, q) -> dict:
    cfg = _plain(copy.deepcopy(cfg))
    if q:
        cfg["quantization"] = dict(q)
        cfg["quantization_config"] = dict(q)
    return cfg


def _verify(out: Path, stem: str, expected: dict, what: str, strict: bool) -> bool:
    produced = json.loads((out / f"{stem}.safetensors.index.json").read_text())["weight_map"]
    base = {re.sub(r"\.(scales|biases)$", ".weight", k) for k in produced}
    missing = sorted(set(expected) - base)
    extra = sorted(base - set(expected))
    if not missing and not extra:
        print(f"  [ok] {what}: {len(expected)} parametri coerenti con il loader")
        return True
    print(f"[!] {what}: {len(missing)} parametri mancanti, {len(extra)} in più")
    for k in missing[:20]:
        print("    mancante:", k)
    for k in extra[:20]:
        print("    in più:  ", k)
    if strict:
        sys.exit("Conversione non coerente con il loader MLX (usa --ignore-mismatch per forzare).")
    return False


def _mtp_quant_config(cfg: dict, out: Path, mtp_prefix: str, bits: int,
                      group_size: int) -> dict:
    """Aggiorna "quantization" se le MTP hanno bit diversi dal resto del modello.

    I loader (mlx-lm, mlx-vlm) leggono parametri per-layer da
    config["quantization"][<percorso del modulo>].
    """
    q_mtp = _quant(bits, group_size)
    q = cfg.get("quantization")
    if q is None:  # modello in bf16, MTP quantizzate
        return _with_quant(cfg, q_mtp)
    if q.get("bits") == bits and q.get("group_size") == group_size:
        return cfg
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    q = dict(q)
    for k in wm:
        if k.startswith(mtp_prefix) and k.endswith(".scales"):
            q[k[: -len(".scales")]] = dict(q_mtp)
    cfg = dict(cfg)
    cfg["quantization"] = q
    cfg["quantization_config"] = dict(q)
    return cfg


def _progress(tag, i, n, writer, t0, every):
    if i % every == 0 or i == n:
        print(f"  [{tag}] {i}/{n} tensori, {_fmt_bytes(writer.total)}, {time.time() - t0:.0f}s")


def _clean_output(out: Path):
    """Rimuove pesi lasciati da conversioni precedenti nella stessa cartella.

    Shard vecchi con numerazione diversa verrebbero caricati insieme ai nuovi
    (i loader usano il glob model*.safetensors) e un vecchio mtp.safetensors
    fa vedere a oMLX un "MTP sidecar".
    """
    stale = [f for pat in ("model*.safetensors", "model.safetensors.index.json",
                           "mtp*.safetensors", "mtp.safetensors.index.json",
                           "mtp_config.json", ".model-part*.safetensors")
             for f in out.glob(pat)]
    if stale:
        print(f"  rimuovo {len(stale)} file di una conversione precedente in {out}")
        for f in stale:
            f.unlink()


# ------------------------------------------------------------------- MTP
def _mtp_draft_config(ck: Checkpoint) -> dict:
    text_cfg = _plain(copy.deepcopy(ck.config))
    depth = int(text_cfg.get("num_nextn_predict_layers") or 1)
    return {
        "model_type": "nemotron_h_mtp",
        "text_config": text_cfg,
        "block_size": depth + 1,
        "tie_word_embeddings": bool(text_cfg.get("tie_word_embeddings", False)),
    }


def _mtp_local_name(ck: Checkpoint, n: str) -> str:
    """Nome logico -> nome relativo alla testa MTP (es. layers.0.eh_proj.weight)."""
    if ck.prefix == "" and n.startswith(ck.lm_prefix):
        n = n[len(ck.lm_prefix):]
    return n[len("mtp."):] if n.startswith("mtp.") else n


def _write_mtp(ck: Checkpoint, writer, names, out_prefix: str, bits: int,
               group_size: int, target) -> int:
    """Scrive le teste MTP con nomi ``out_prefix + layers.N...``; ritorna i layer quantizzati."""
    from .mlx_export import Exporter

    qpaths = target.quantizable()
    ex = Exporter(writer, lambda n: n.endswith(".weight")
                  and n[len(out_prefix):-7] in qpaths,
                  bits, group_size, n_experts=ck.config.get("n_routed_experts"))
    t0 = time.time()
    for i, n in enumerate(ck.iter_by_file(names), 1):
        ex.add(out_prefix + _mtp_local_name(ck, n), ck.load(n))
        _progress("mtp", i, len(names), writer, t0, 50)
    ex.flush_groups()
    return ex.n_quantized


def export_mtp(ck: Checkpoint, out: Path, bits: int, group_size: int,
               mtp_pattern: str, strict: bool = True) -> bool:
    """Scrive le teste MTP come drafter ``nemotron_h_mtp`` di mlx-vlm.

    È una cartella-modello autonoma (config.json + model.safetensors) che
    mlx-vlm carica come modello di draft per lo speculative decoding.
    """
    from .mlx_export import ShardWriter, copy_tokenizer
    from .targets import TargetError, mtp_target

    names = ck.mtp_names(mtp_pattern)
    if not names:
        print("[!] nessun tensore MTP nel checkpoint: niente drafter.")
        return False
    draft_cfg = _mtp_draft_config(ck)
    try:
        target = mtp_target(draft_cfg, group_size)
    except TargetError as e:
        if strict:
            sys.exit(str(e))
        print(f"[!] salto il drafter MTP: {e}")
        return False

    out.mkdir(parents=True, exist_ok=True)
    _clean_output(out)
    writer = ShardWriter(out, stem="model", max_bytes=1 << 62)
    n_q = _write_mtp(ck, writer, names, "", bits, group_size, target)
    writer.finish()
    _verify(out, "model", target.expected(), "drafter MTP", strict)
    cfg = _with_quant(draft_cfg, _quant(bits, group_size) if n_q else None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    copy_tokenizer(ck.path, out)
    print(f"  [mtp] drafter nemotron_h_mtp -> {out} ({_fmt_bytes(writer.total)})")
    return True


def cmd_extract_mtp(a):
    from .mlx_export import require_mlx

    require_mlx()
    path = resolve_model(a.model, mtp_only=True, mtp_pattern=a.mtp_pattern)
    ck = Checkpoint(path, a.lm_prefix)
    out = Path(a.output)
    print(f"Estraggo le teste MTP da {path} -> {out}")
    export_mtp(ck, out, a.bits, a.group_size, a.mtp_pattern, strict=not a.ignore_mismatch)
    print("Fatto.")


# ---------------------------------------------------------------- convert
def cmd_convert(a):
    from .mlx_export import Exporter, ShardWriter, copy_aux_files, require_mlx
    from .targets import TargetError, text_target, vlm_target

    require_mlx()
    if a.mtp_bits is None:
        a.mtp_bits = a.bits
    path = resolve_model(a.model, mtp_only=False, mtp_pattern=a.mtp_pattern)
    ck = Checkpoint(path, a.lm_prefix)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    _clean_output(out)
    print(json.dumps(ck.summary(), indent=2))
    q = _quant(a.bits, a.group_size)

    vlm = ck.is_vl and not a.text_only
    if vlm:
        # VLM completo per mlx-vlm/oMLX: config multimodale originale + tutti i pesi
        cfg = _with_quant(ck.full_config, q)
        ck.prefix = ""
        print(f"Modello multimodale ({cfg.get('model_type')}): converto LM + encoder "
              f"visivo/proiettore nel formato mlx-vlm")
    else:
        cfg = _with_quant(ck.config, q)
        cfg.setdefault("model_type", "nemotron_h")
        if ck.is_vl:
            print("--text-only: converto solo il language model (mlx-lm), senza visione")
    try:
        target = (vlm_target if vlm else text_target)(_plain(cfg), a.group_size)
    except TargetError as e:
        sys.exit(str(e))
    qpaths = target.quantizable()

    mtp_rx = re.compile(a.mtp_pattern)
    all_names = ck.logical_names()
    names = [n for n in all_names if not mtp_rx.search(n)]
    mtp_names = [n for n in all_names if mtp_rx.search(n)]
    mtp_mode = "none" if a.no_mtp else a.mtp_mode
    mtp_target_ = None
    if mtp_mode == "embed" and mtp_names:
        from .targets import mtp_target
        try:
            mtp_target_ = mtp_target(_mtp_draft_config(ck), a.group_size)
        except TargetError as e:
            print(f"[!] non posso incorporare le MTP: {e}")
            mtp_mode = "none"
    elif mtp_mode == "embed":
        print("[!] nessun tensore MTP nel checkpoint: niente da incorporare.")
        mtp_mode = "none"
    # nome dei tensori MTP nel checkpoint MLX: quello letto dai loader di oMLX
    mtp_prefix = (ck.lm_prefix if vlm else "") + "mtp."
    # i pesi del LM (enormi) vanno in streaming; il resto (visione, proiettore,
    # audio: piccoli) passa dai sanitize di mlx-vlm come in mlx_vlm.convert
    stream = [n for n in names if not vlm or n.startswith(ck.lm_prefix)]
    rest = [n for n in names if vlm and not n.startswith(ck.lm_prefix)]

    writer = ShardWriter(out, stem="model", max_bytes=int(a.shard_size_gb * (1 << 30)))
    ex = Exporter(writer, lambda n: n.endswith(".weight") and n[:-7] in qpaths,
                  a.bits, a.group_size, n_experts=ck.config.get("n_routed_experts"))
    t0 = time.time()
    for i, n in enumerate(ck.iter_by_file(stream), 1):
        ex.add(n, ck.load(n))
        _progress("LM", i, len(stream), writer, t0, 200)
    if rest:
        import mlx.core as mx

        extra = target.sanitize({n: mx.array(ck.load(n)) for n in rest})
        for i, (n, arr) in enumerate(sorted(extra.items()), 1):
            ex.add(n, arr)
            _progress("visione", i, len(extra), writer, t0, 100)
    n_mtp_q = 0
    if mtp_mode == "embed":
        ex.flush_groups()
        n_mtp_q = _write_mtp(ck, writer, mtp_names, mtp_prefix, a.mtp_bits,
                             a.group_size, mtp_target_)
    files = ex.finish()

    expected = dict(target.expected())
    if mtp_mode == "embed":
        expected.update({mtp_prefix + k: v for k, v in mtp_target_.expected().items()})
    _verify(out, "model", expected, "modello" + (" + MTP" if mtp_mode == "embed" else ""),
            not a.ignore_mismatch)
    if n_mtp_q:
        cfg = _mtp_quant_config(cfg, out, mtp_prefix, a.mtp_bits, a.group_size)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    copied = copy_aux_files(path, out)
    print(f"  file copiati: {', '.join(copied) or '-'}")
    from .tokenizer import ensure_tokenizer
    tok_src = tokenizer_source(a.model, path, a.tokenizer_from)
    tok_ok = tok_src is not None and ensure_tokenizer(tok_src, out)

    if mtp_mode == "embed":
        print(f"  [mtp] teste MTP incorporate come {mtp_prefix}* "
              f"({'quantizzate a ' + str(a.mtp_bits) + ' bit' if n_mtp_q else 'bf16'})")
        if vlm:
            print("  [!] oMLX oggi esegue Lightning MTP per Nemotron solo col motore testuale\n"
                  "      (mlx-lm). Per usarlo riconverti con --text-only (senza visione).")
    elif mtp_mode == "drafter":
        mtp_out = Path(a.mtp_output) if a.mtp_output else out.with_name(out.name + "-mtp")
        export_mtp(ck, mtp_out, a.mtp_bits, a.group_size, a.mtp_pattern, strict=False)
    print(f"Fatto: {out} ({len(files)} shard) in {time.time() - t0:.0f}s")
    if not tok_ok:
        print("[!] ATTENZIONE: il tokenizer non è caricabile, oMLX/mlx-lm daranno errore.")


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
        p.add_argument("--tokenizer-from", default=None,
                       help="repo HF o cartella da cui prendere il tokenizer "
                            "(se la copia locale del modello non lo contiene)")
        p.add_argument("--lm-prefix", default="auto",
                       help="prefisso del language model da togliere (modelli VL); "
                            "'auto' lo ricava da backbone.embeddings.weight")

    p = sub.add_parser("inspect", help="mostra formato, config e tensori MTP")
    common(p)
    p.add_argument("--list-all", action="store_true", help="elenca tutti i tensori")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("extract-mtp",
                       help="estrae solo le teste MTP come drafter MLX (nemotron_h_mtp)")
    common(p)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--bits", type=int, default=4, choices=[4, 8, 16],
                   help="16 = nessuna quantizzazione (bf16)")
    p.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    p.add_argument("--ignore-mismatch", action="store_true")
    p.set_defaults(fn=cmd_extract_mtp)

    p = sub.add_parser("fix-tokenizer",
                       help="ripara il tokenizer di una cartella già convertita")
    common(p)
    p.add_argument("-o", "--output", required=True, help="cartella convertita da sistemare")
    p.set_defaults(fn=cmd_fix_tokenizer)

    p = sub.add_parser("convert",
                       help="converte tutto il modello in MLX (MTP incluse)")
    common(p)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    p.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    p.add_argument("--mtp-bits", type=int, default=None, choices=[4, 8, 16],
                   help="bit delle teste MTP (default: come --bits)")
    p.add_argument("--mtp-mode", choices=["embed", "drafter", "none"], default="embed",
                   help="embed: teste MTP dentro il checkpoint (mtp.*), formato letto da "
                        "oMLX Lightning MTP [default]; drafter: cartella separata "
                        "nemotron_h_mtp per mlx-vlm; none: niente MTP")
    p.add_argument("--no-mtp", action="store_true", help="come --mtp-mode none")
    p.add_argument("--mtp-output", help="cartella del drafter (--mtp-mode drafter); "
                                        "default <output>-mtp")
    p.add_argument("--text-only", action="store_true",
                   help="per i modelli VL: converti solo il language model (mlx-lm)")
    p.add_argument("--shard-size-gb", type=float, default=5.0)
    p.add_argument("--ignore-mismatch", action="store_true")
    p.set_defaults(fn=cmd_convert)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
