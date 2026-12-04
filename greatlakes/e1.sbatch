#!/bin/bash
#SBATCH --job-name=wod_e1
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.log
# Runs planners on whatever has been extracted so far (CPU is enough), then builds tables + figures.
# Override: PLANNERS=... OUT=... sbatch greatlakes/e1.sbatch
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
PLANNERS=${PLANNERS:-const_vel,ltf,tf_zero}
OUT=${OUT:-results/e1}
cd $SLURM_SUBMIT_DIR
python scripts/run_e1.py --data $WORK/extracted --ckpt-root $HOME/rob535/checkpoints --planners $PLANNERS --out $OUT
python scripts/make_tables.py --csv $OUT/per_frame.csv --out $OUT
echo "Send back: $OUT/per_frame.csv, $OUT/tables/*.md, $OUT/figures/*.png (numbers/plots only, no Waymo data)."
