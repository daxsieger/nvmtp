"""Verifica e ripara il tokenizer della cartella convertita.

oMLX/mlx-lm caricano il tokenizer con ``AutoTokenizer.from_pretrained(cartella)``
e serve un tokenizer "fast" (``tokenizer.json``). Se la copia dei file del
modello sorgente non basta, lo si ricostruisce dal sorgente (anche da una
sottocartella) e lo si salva con ``save_pretrained``, che scrive tokenizer.json:
così il caricamento non richiede più sentencepiece/tiktoken.
"""

from __future__ import annotations

import shutil
from pathlib import Path

TOKENIZER_PATTERNS = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt",
    "*.tiktoken", "chat_template.jinja", "chat_template.json",
)


def _try_load(path: Path):
    try:
        import logging

        from transformers import AutoTokenizer
        from transformers.utils import logging as tlog

        tlog.set_verbosity_error()
        logging.getLogger("transformers").setLevel(logging.ERROR)
        return AutoTokenizer.from_pretrained(str(path)), None
    except Exception as e:  # noqa: BLE001
        return None, e


def _vocab_size(path: Path):
    import json

    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return (cfg.get("text_config") or cfg.get("llm_config") or cfg).get("vocab_size")


def _ok(path: Path) -> bool:
    tok, _ = _try_load(path)
    if not (tok is not None and getattr(tok, "is_fast", False)
            and (path / "tokenizer.json").is_file()):
        return False
    vs = _vocab_size(path)
    if vs is not None and len(tok) > vs:
        raise ValueError(f"il tokenizer ha {len(tok)} token, più dei {vs} del modello: "
                         "non è il tokenizer di questo modello")
    return True


def has_tokenizer(src: Path) -> bool:
    """Il sorgente contiene almeno un file da cui costruire un tokenizer?"""
    return any(Path(f).name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                                "vocab.json") or f.endswith(".tiktoken")
               for f in tokenizer_files(Path(src)))


def tokenizer_files(src: Path) -> list[str]:
    found = set()
    for pat in TOKENIZER_PATTERNS:
        for f in src.rglob(pat):
            if f.is_file() and ".cache" not in f.parts:
                found.add(str(f.relative_to(src)))
    return sorted(found)


def _candidates(src: Path) -> list[Path]:
    dirs = [src]
    subs = sorted({f.parent for pat in ("tokenizer.json", "tokenizer_config.json",
                                        "tokenizer.model", "*.tiktoken")
                   for f in src.rglob(pat)
                   if f.parent != src and ".cache" not in f.parts
                   and len(f.relative_to(src).parts) <= 3})
    pref = ("tok", "llm", "language", "text")
    subs.sort(key=lambda d: (not any(p in d.name.lower() for p in pref), str(d)))
    return dirs + subs


def ensure_tokenizer(src: Path, out: Path) -> bool:
    """True se la cartella ``out`` ha un tokenizer caricabile da mlx-lm/oMLX."""
    src, out = Path(src), Path(out)
    try:
        return _ensure(src, out)
    except ValueError as e:
        print(f"[!] {e}")
        return False


def _ensure(src: Path, out: Path) -> bool:
    if _ok(out):
        print("  [ok] tokenizer caricabile (tokenizer.json)")
        return True
    errors = []
    for d in _candidates(src):
        if d != src:  # tokenizer in una sottocartella del sorgente
            for pat in TOKENIZER_PATTERNS:
                for f in d.glob(pat):
                    shutil.copy2(f, out / f.name)
            if _ok(out):
                print(f"  [ok] tokenizer copiato da {d.relative_to(src)}/")
                return True
        tok, err = _try_load(d)
        if tok is None:
            errors.append(f"{d}: {type(err).__name__}: {str(err).splitlines()[0][:200]}")
            continue
        if not getattr(tok, "is_fast", False):
            errors.append(f"{d}: tokenizer non 'fast' ({type(tok).__name__})")
            continue
        tok.save_pretrained(str(out))
        if _ok(out):
            where = "" if d == src else f" ({d.relative_to(src)}/)"
            print(f"  [ok] tokenizer ricostruito dal modello sorgente{where} "
                  "e salvato come tokenizer.json")
            return True
    files = tokenizer_files(src)
    print("[!] non riesco a preparare un tokenizer caricabile da mlx-lm/oMLX.")
    print(f"    file del tokenizer nel sorgente {src}: {', '.join(files) or 'nessuno'}")
    for e in errors:
        print(f"    - {e}")
    return False
