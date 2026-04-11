#!/usr/bin/env bash
# Launch Whispr Flow with CUDA libraries in the library path.
set -euo pipefail

export LD_LIBRARY_PATH="/usr/local/lib/ollama/cuda_v12${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec whispr-flow "$@"
