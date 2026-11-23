#!/bin/bash
#BSUB -q gpuh100
#BSUB -J cyp_molformer[1-2]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/molformer_%J_%I.out
#BSUB -e outputs/molformer_%J_%I.err
set -euo pipefail

# Part 4: frozen MoLFormer embeddings + readout, one job per task, seed 42.
#   bsub < jobs/molformer.sh
# The first run encodes every molecule and caches it.
OVERRIDES="${OVERRIDES:-}"

source .venv/bin/activate 2>/dev/null || true
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

case "$LSB_JOBINDEX" in
    1) TASK=regression     ;;
    2) TASK=classification ;;
    *) echo "Unexpected LSB_JOBINDEX=$LSB_JOBINDEX" >&2; exit 2 ;;
esac

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'
for f in train val; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2; exit 2; }
done

echo "MoLFormer: $TASK"
python -u finetune.py model=molformer task="$TASK" seed=42 device=cuda eval_test=false \
    "hydra.run.dir=runs/$TASK/molformer/molformer_${LSB_JOBID}_${LSB_JOBINDEX}" $OVERRIDES
