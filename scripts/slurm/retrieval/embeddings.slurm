#!/bin/bash
#SBATCH --job-name=emb-train
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=emb_train_%j.out
#SBATCH --error=emb_train_%j.err

set -euo pipefail
# (Optional) modules for your cluster
#module purge || true
#module load GCCcore/11.3.0 || true
#module load Python/3.10.4 || true
#module load CUDA/12.1.1 || true

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

# Important: pin the venv so uv doesn't create ephemeral envs per job
export UV_PROJECT_ENVIRONMENT="$PWD/.env"

if [[ $# -lt 1 ]]; then
  echo "Usage:"
  echo "  sbatch embeddings.slurm -- --train-file data/train.tsv --eval-file data/dev.tsv \\"
  echo "      --base-model intfloat/multilingual-e5-base --output-dir runs/emb_retriever \\"
  echo "      --epochs 3 --batch-size 64 --lr 2e-5 --max-len 128 --seed 42 \\"
  echo "      [--fp16] [--grad-accum 1] [--warmup-ratio 0.1] [--save-every 1000]"
  exit 2
fi

echo "Command args: $*"
echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

export XFORMERS_DISABLED=1
export FLASH_ATTENTION_DISABLE=1
export PYTHONUNBUFFERED=1
export CUDA_LAUNCH_BLOCKING=1

module purge || true
module load GCCcore/11.3.0 || true
module load Python/3.10.4 || true

source ./scripts/load_modules.sh

nvidia-smi
python - <<'PY'
import torch
print("torch", torch.__version__)
print("torch cuda", torch.version.cuda)
print("is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
PY

# Everything after -- is forwarded to python script.
# Expected script: trains a bi-encoder/SentenceTransformer with contrastive loss.
uv run ./scripts/python/retrieval/embeddings.py "$@"

