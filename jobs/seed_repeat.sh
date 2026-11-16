#!/bin/bash
#BSUB -q gpuh100
#BSUB -J cyp_seed[1-9]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/seed_%J_%I.out
#BSUB -e outputs/seed_%J_%I.err
set -euo pipefail

# Variants 2, 3 and 4 over three seeds each. The leaders are 0.0072 apart on
# regression and 0.0004 on classification, which one seed cannot separate.
# Variant 1 is skipped: it trails by 10% and 54%, so seeds will not save it.
#   bsub < jobs/seed_repeat.sh
#   bsub -env "TASK=classification" < jobs/seed_repeat.sh
#
# cfg.seed is weight init and batch order only. The split seed stays 42.
# Validation only: eval_test=false.
TASK="${TASK:-regression}"
OVERRIDES="${OVERRIDES:-}"

cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
module load python3/3.12.11
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
case "$TASK" in regression|classification) ;; *) echo "Invalid TASK=$TASK" >&2; exit 2;; esac

# Written out per index, not indexed into an array: array base differs between
# shells, and a silently empty seed would ruin the comparison.
case "$LSB_JOBINDEX" in
    1) VARIANT=(model.freeze_encoder=false model.freeze_epochs=0);  SEED=42; TAG="v2" ;;
    2) VARIANT=(model.freeze_encoder=false model.freeze_epochs=0);  SEED=1;  TAG="v2" ;;
    3) VARIANT=(model.freeze_encoder=false model.freeze_epochs=0);  SEED=2;  TAG="v2" ;;
    4) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=10); SEED=42; TAG="v4" ;;
    5) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=10); SEED=1;  TAG="v4" ;;
    6) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=10); SEED=2;  TAG="v4" ;;
    7) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=5);  SEED=42; TAG="v3" ;;
    8) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=5);  SEED=1;  TAG="v3" ;;
    9) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=5);  SEED=2;  TAG="v3" ;;
    *) echo "Unexpected LSB_JOBINDEX=$LSB_JOBINDEX" >&2; exit 2 ;;
esac
[[ -n "${SEED:-}" ]] || { echo "Empty SEED for index $LSB_JOBINDEX" >&2; exit 2; }

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'
for f in train val; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2; exit 2; }
done

echo "Seed repeat $LSB_JOBINDEX: $TAG seed=$SEED ${VARIANT[*]}"
python -u finetune.py model=atom_jepa task="$TASK" seed="$SEED" device=cuda \
    model.precision=bf16 train.batch_size=32 eval_test=false "${VARIANT[@]}" \
    "hydra.run.dir=runs/$TASK/atom_jepa/seed_${LSB_JOBID}_${TAG}_s${SEED}" $OVERRIDES
