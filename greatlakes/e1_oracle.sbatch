#!/bin/bash
#SBATCH --job-name=e1_oracle
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log
# Sanity check 1 (no images, no models, a few minutes) + E1 tables/figures with CIs from the finished E1 run.
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
cd $SLURM_SUBMIT_DIR
python scripts/run_e1.py --data $WORK/extracted --planners oracle_log --out results/e1_oracle
python scripts/sanity_checks.py --e1 results/e1_oracle/per_frame.csv
python scripts/make_tables.py --csv results/e1/per_frame.csv --out results/e1
cat results/e1/tables/e1_main.md results/e1/tables/e2_lidar_ablation.md
