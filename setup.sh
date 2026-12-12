#!/usr/bin/env bash
# Crea (o aggiorna) la venv di nvmtp in ./.venv
# Uso: ./setup.sh [--force]   (--force ricrea la venv da zero)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${NVMTP_VENV:-$ROOT/.venv}"

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" != "arm64" ]; then
    echo "[!] MLX richiede Apple Silicon (arm64); questo Mac è $(uname -m)." >&2
    echo "    Se il terminale gira sotto Rosetta, aprilo in modalità nativa." >&2
    exit 1
fi

# Python >= 3.10 (il python3 di sistema su macOS è spesso 3.9)
find_python() {
    for p in "${NVMTP_PYTHON:-}" python3.13 python3.12 python3.11 python3.10 python3 \
             /opt/homebrew/bin/python3; do
        [ -n "$p" ] || continue
        command -v "$p" >/dev/null 2>&1 || continue
        if "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
            echo "$p"; return 0
        fi
    done
    return 1
}

if ! PY="$(find_python)"; then
    echo "[!] Serve Python >= 3.10. Installalo con:  brew install python@3.12" >&2
    echo "    oppure indica l'interprete con:  NVMTP_PYTHON=/percorso/python3 ./setup.sh" >&2
    exit 1
fi

if [ "${1:-}" = "--force" ] && [ -d "$VENV" ]; then
    echo "[setup] rimuovo $VENV"
    rm -rf "$VENV"
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "[setup] creo la venv in $VENV con $("$PY" --version) ($PY)"
    "$PY" -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install -q --upgrade pip
if [ "$(uname -s)" != "Darwin" ]; then
    # fuori dal Mac (solo per test): MLX in versione CPU
    "$VENV/bin/python" -m pip install -q "mlx[cpu]"
fi
echo "[setup] installo nvmtp e dipendenze (mlx, mlx-lm, huggingface_hub, numpy)..."
"$VENV/bin/python" -m pip install -q -e "$ROOT[test]"

echo "[setup] verifica..."
"$VENV/bin/python" - <<'PY'
import mlx.core as mx, mlx_lm, mlx_vlm, nvmtp
print(f"  nvmtp {nvmtp.__version__} | mlx {mx.__version__} | mlx-lm {mlx_lm.__version__}"
      f" | mlx-vlm {mlx_vlm.__version__} | device {mx.default_device()}")
PY

echo "[setup] ok. Ora usa:  $ROOT/nvmtp.sh --help"
