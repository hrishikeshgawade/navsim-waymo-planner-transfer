#!/bin/bash
#SBATCH --job-name=wod_extract
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=07:30:00
#SBATCH --output=%x_%j.log
# Usage: sbatch greatlakes/extract.sbatch 0/2   (and 1/2 in a second job). Resumable: just resubmit.
set -euo pipefail
export PYTHONUNBUFFERED=1
SHARD=${1:-0/1}
. $HOME/rob535/venv/bin/activate
export PATH=$HOME/google-cloud-sdk/bin:$PATH
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
mkdir -p $WORK && chmod 700 $WORK          # Waymo licence: keep it private to you
cd $SLURM_SUBMIT_DIR
python tools/wod_extract/fetch_extract.py --n-files ${NFILES:-94} --shard $SHARD --no-score \
  --out $WORK/extracted --tmp $WORK/tmp_$(echo $SHARD | tr / _)
