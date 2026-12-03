#!/bin/bash
#SBATCH --job-name=wod_e1
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
# Runs const-vel, LTF, TF-zero on whatever has been extracted so far (CPU is enough: ~0.25 s/frame).
set -euo pipefail
. $HOME/rob535/venv/bin/activate
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
cd $SLURM_SUBMIT_DIR
python scripts/run_e1.py --data $WORK/extracted --ckpt-root $HOME/rob535/checkpoints \
  --planners const_vel,ltf,tf_zero --out results/e1
echo "Send back: results/e1/e1_summary.md and results/e1/per_frame.csv (numbers only, no Waymo data)."
