#!/usr/bin/env bash
# Wrapper di nvmtp: crea la venv al primo avvio e poi esegue il comando.
#
#   ./nvmtp.sh inspect     nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
#   ./nvmtp.sh extract-mtp nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./super-mtp-4bit
#   ./nvmtp.sh convert     nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./super-mlx-4bit
#   ./nvmtp.sh test        # esegue i test
#   ./nvmtp.sh setup       # ricrea la venv da zero
#
# Variabili utili: HF_TOKEN (modelli gated), HF_HOME (dove salvare i download),
# NVMTP_VENV (percorso della venv), NVMTP_PYTHON (interprete da usare).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${NVMTP_VENV:-$ROOT/.venv}"

case "${1:-}" in
    setup)
        exec "$ROOT/setup.sh" --force ;;
    test)
        [ -x "$VENV/bin/python" ] || "$ROOT/setup.sh"
        shift
        cd "$ROOT" && exec "$VENV/bin/python" -m pytest -q tests "$@" ;;
esac

if [ ! -x "$VENV/bin/nvmtp" ]; then
    echo "[nvmtp] venv non trovata: la creo (solo la prima volta)..."
    "$ROOT/setup.sh"
fi

# Evita che il Mac vada in stop durante conversioni lunghe
if [ "$(uname -s)" = "Darwin" ] && command -v caffeinate >/dev/null 2>&1 \
   && [ "${1:-}" != "inspect" ] && [ "${NVMTP_NO_CAFFEINATE:-0}" != "1" ]; then
    exec caffeinate -i "$VENV/bin/nvmtp" "$@"
fi
exec "$VENV/bin/nvmtp" "$@"
