#!/bin/bash
#BSUB -q gpuh100
#BSUB -J BO_molformer_classification
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -o outputs/bo_molformer_%J.out
#BSUB -e outputs/bo_molformer_%J.err

cd "$LS_SUBCWD"
module load python3/3.12.11
source .venv/bin/activate

export HF_HOME="$PWD/.hf_cache"

python -u BO_molformer_classification.py