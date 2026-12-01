#!/bin/bash
# =====================================================================================
#  Steer MNIST example: a small CNN (~10 s/epoch) that Steer watches and steers live.
#  Submit FROM THE FOLDER HOLDING mnist.py:
#       sbatch train.sbatch
#  Re-run with changes (sbatch passes your shell's env to the job):
#       STEER_OVERRIDES='{"lr":0.01}' sbatch train.sbatch
#  Bug demo (learning rate far too high, for the agents to catch):
#       MNIST_MAX_LR=3.0 sbatch train.sbatch
#  One-time setup on the login node (compute nodes may have no internet for downloads):
#       conda activate Diffusion && pip install -U steer-ml pandas
#       python -c "import torchvision; torchvision.datasets.MNIST('steer-data', train=True, download=True)"   # in this folder
#       echo 'sk_...' > ~/.steer_key && chmod 600 ~/.steer_key
# =====================================================================================
#SBATCH --job-name=steer-mnist
#SBATCH --output=results/slurm_%x_%j.out
#SBATCH --error=results/slurm_%x_%j.err
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f mnist.py ] || { echo "Submit from the folder holding mnist.py"; exit 1; }
mkdir -p results

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-Diffusion}"   # any env with torch, torchvision, pandas and steer-ml

export STEER_SERVER=https://steer-kzir.onrender.com
STEER_API_KEY=$(cat ~/.steer_key)          # key in a private file, never in this script
export STEER_API_KEY
export MNIST_ROOT=steer-data                # next to this script; downloaded once from the login node
[ -d "$MNIST_ROOT/MNIST/raw" ] || { echo "No MNIST in $PWD/$MNIST_ROOT: download it from the login node first (see the header)"; exit 1; }
export PYTHONUNBUFFERED=1                   # epoch lines reach the .out file as they happen
# If env vars don't reach the job on your cluster, paste the re-run line here instead:
# export STEER_OVERRIDES='{"lr":0.01}'

echo "Host: $(hostname) | steer-ml $(python -c 'import importlib.metadata as m; print(m.version("steer-ml"))') | overrides: ${STEER_OVERRIDES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python mnist.py
