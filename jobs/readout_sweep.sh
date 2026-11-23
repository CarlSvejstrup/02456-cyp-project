#!/bin/bash
#BSUB -q gpuh100
#BSUB -J cyp_readout[1-9]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/readout_%J_%I.out
#BSUB -e outputs/readout_%J_%I.err
set -euo pipefail

# Part 3, direction C: readout architecture. Three heads over three seeds each.
#   bsub < jobs/readout_sweep.sh
#   bsub -env "TASK=classification" < jobs/readout_sweep.sh
# Seed extension (seeds 3-4):
#   bsub -J "cyp_readout[10-15]" -env "TASK=classification" < jobs/readout_sweep.sh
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

# Heads: linear, mlp default, wider mlp.
case "$LSB_JOBINDEX" in
    1) VARIANT=(readout=linear);                                           SEED=42; TAG="linear"  ;;
    2) VARIANT=(readout=linear);                                           SEED=1;  TAG="linear"  ;;
    3) VARIANT=(readout=linear);                                           SEED=2;  TAG="linear"  ;;
    4) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=512);  SEED=42; TAG="mlp512"  ;;
    5) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=512);  SEED=1;  TAG="mlp512"  ;;
    6) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=512);  SEED=2;  TAG="mlp512"  ;;
    7) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=1024); SEED=42; TAG="mlp1024" ;;
    8) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=1024); SEED=1;  TAG="mlp1024" ;;
    9) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=1024); SEED=2;  TAG="mlp1024" ;;
    # Seed extension: seeds 3-4.
    10) VARIANT=(readout=linear);                                           SEED=3; TAG="linear"  ;;
    11) VARIANT=(readout=linear);                                           SEED=4; TAG="linear"  ;;
    12) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=512);  SEED=3; TAG="mlp512"  ;;
    13) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=512);  SEED=4; TAG="mlp512"  ;;
    14) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=1024); SEED=3; TAG="mlp1024" ;;
    15) VARIANT=(readout=mlp readout.num_layers=3 readout.hidden_dim=1024); SEED=4; TAG="mlp1024" ;;
    *) echo "Unexpected LSB_JOBINDEX=$LSB_JOBINDEX" >&2; exit 2 ;;
esac
[[ -n "${SEED:-}" ]] || { echo "Empty SEED for index $LSB_JOBINDEX" >&2; exit 2; }

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'
for f in train val; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2; exit 2; }
done

echo "Readout $LSB_JOBINDEX: $TAG seed=$SEED ${VARIANT[*]}"
python -u finetune.py model=atom_jepa task="$TASK" seed="$SEED" device=cuda \
    model.precision=bf16 train.batch_size=32 eval_test=false \
    model.freeze_encoder=false model.freeze_epochs=0 "${VARIANT[@]}" \
    "hydra.run.dir=runs/$TASK/atom_jepa/readout_${LSB_JOBID}_${TAG}_s${SEED}" $OVERRIDES
