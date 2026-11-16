#!/bin/bash
#BSUB -q gpuh100
#BSUB -J cyp_freeze[1-4]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/freeze_%J_%I.out
#BSUB -e outputs/freeze_%J_%I.err
set -euo pipefail

# Part 3, direction 1: freezing strategy for Atom-JEPA on an H100.
# A job array: one freezing variant per index, everything else identical.
#   bsub < jobs/freeze_sweep.sh
#   bsub -env "TASK=classification" < jobs/freeze_sweep.sh
# TASK: regression | classification
# OVERRIDES: extra Hydra overrides separated by spaces, e.g. OVERRIDES="train.epochs=50"
# Follow the array with: bjobs -A
TASK="${TASK:-regression}"
OVERRIDES="${OVERRIDES:-}"

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
module load python3/3.12.11
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Keep Hugging Face cache consistent with the pre-download command in README.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
case "$TASK" in regression|classification) ;; *) echo "Invalid TASK=$TASK" >&2; exit 2;; esac
# freeze_encoder is the state at epoch 1; freeze_epochs=0 means it never changes.
case "$LSB_JOBINDEX" in
    1) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=0)  ;;  # frozen backbone
    2) VARIANT=(model.freeze_encoder=false model.freeze_epochs=0)  ;;  # full fine-tuning
    3) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=5)  ;;  # unfreeze at epoch 6
    4) VARIANT=(model.freeze_encoder=true  model.freeze_epochs=10) ;;  # unfreeze at epoch 11
    *) echo "Unexpected LSB_JOBINDEX=$LSB_JOBINDEX" >&2; exit 2 ;;
esac
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'

# Data must be prepared first with: bsub < prepare_data.sh
for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2; exit 2; }
done
# Results go to runs/<task>/<model>/<timestamp>/ (set in conf/config.yaml).
echo "Variant $LSB_JOBINDEX: ${VARIANT[*]}"
# eval_test=false: sweeps pick on validation. Test is only touched in Part 5.
python -u finetune.py model=atom_jepa task="$TASK" seed=42 device=cuda \
    model.precision=bf16 train.batch_size=32 eval_test=false "${VARIANT[@]}" \
    "hydra.run.dir=runs/$TASK/atom_jepa/freeze_${LSB_JOBID}_v${LSB_JOBINDEX}" $OVERRIDES
