#!/usr/bin/env bash
# Downloads the three GGUF quantizations we benchmark.
# Prereq: `pip install huggingface_hub` AND you must have accepted the license at
#   https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF
set -euo pipefail

REPO="bartowski/Llama-3.2-3B-Instruct-GGUF"
mkdir -p models

huggingface-cli download "$REPO" \
  --include "Llama-3.2-3B-Instruct-Q4_K_M.gguf" \
            "Llama-3.2-3B-Instruct-Q8_0.gguf" \
            "Llama-3.2-3B-Instruct-f16.gguf" \
  --local-dir models/

echo "done. files:"
ls -lh models/
