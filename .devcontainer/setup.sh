#!/usr/bin/env bash
# Runs once when the codespace (or local dev container) is created.
set -euo pipefail

# CPU-only PyTorch: the default wheel bundles several GB of CUDA libraries.
python -m pip install --user torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --user -r backend/requirements.txt -r backend/requirements-dev.txt

# Download the model now (about 1.6 GB) so the first start only has to load it.
python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='facebook/bart-large-mnli')"

echo
echo "Setup done. Start the app with:  bash scripts/dev.sh"
