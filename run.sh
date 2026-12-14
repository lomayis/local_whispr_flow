#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="$root/venv"
[[ -x "$venv/bin/python" ]] || venv="$root/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    echo "Create the environment with python3.12 -m venv venv && venv/bin/pip install -e ." >&2
    exit 1
fi
export PATH="$venv/bin:$PATH"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
for dir in /usr/local/lib/ollama/cuda_v12 "$venv"/lib/python*/site-packages/nvidia/*/lib; do
    if [[ -d "$dir" ]]; then
        export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
exec "$venv/bin/python" -m whispr_flow.main "$@"
