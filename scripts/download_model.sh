#!/usr/bin/env bash
# Background: mkdir -p results && nohup bash scripts/download_model.sh > results/model-download.log 2>&1 &
# Watch progress: tail -f results/model-download.log
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
mkdir -p "$PROJECT_ROOT/results"
cd "$PROJECT_ROOT"

MODEL="${1:-$(python -c 'from model_config import EMBEDDING_MODEL_NAME; print(EMBEDDING_MODEL_NAME)')}"

echo "Preparing local model cache for: $MODEL"
echo "The Hugging Face cache retains partial downloads; rerunning resumes them."
unset HF_HUB_OFFLINE
export HF_HUB_DISABLE_XET=1
python -u -c "from huggingface_hub import snapshot_download as d; import sys; print(d(sys.argv[1]))" "$MODEL"
python -u model_cache.py "$MODEL"
python -u -c "from sentence_transformers import SentenceTransformer as S; import sys; m=S(sys.argv[1]); print('DONE, dimension', len(m.encode(['hello'])[0]))" "$MODEL"
