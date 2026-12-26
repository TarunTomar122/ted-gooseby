#!/bin/bash
#SBATCH -p Teaching
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/ted2/logs/%x-%j.out
cd "$HOME/ted2"; hostname
export XLA_FLAGS=--xla_gpu_triton_gemm_any=true
exec "$HOME/biped/train/.venv/bin/python" -u ${ENTRY:-run.py} "$@"
