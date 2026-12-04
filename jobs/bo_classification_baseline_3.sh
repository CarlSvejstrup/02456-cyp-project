#!/bin/bash
#BSUB -q hpc
#BSUB -J BO_classification_3
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 24:00
#BSUB -o outputs/bo_%J.out
#BSUB -e outputs/bo_%J.err

set -e

cd "$LS_SUBCWD"
module load python3/3.12.11
source .venv/bin/activate

export HF_HOME="$PWD/.hf_cache"
export CYP_BO_RESULTS_DIR="/work3/$USER/cyp-project-bo/results/classification_baseline_3"

python -u BO_classification_baseline_3.py
