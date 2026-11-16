#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_setup
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 5GB
#BSUB -W 01:00
#BSUB -o outputs/setup_%J.out
#BSUB -e outputs/setup_%J.err
set -euo pipefail

# One-time setup: build .venv with the README's packages (torch 2.6.0 + cu124).
cd "${LS_SUBCWD:?Submit using bsub from the repo root}"
module load python3/3.12.11

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-cache-dir -r requirements.txt

# Download the Atom-JEPA weights once, so the four sweep jobs do not race for them.
export HF_HOME="$PWD/.hf_cache"
python -c "from atom_jepa import AtomJEPA; AtomJEPA.from_pretrained('molecules', device='cpu', precision='fp32', cuequivariance=False); print('weights ok')"

python -c "import torch, atom_jepa, rdkit, hydra, lightgbm; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
