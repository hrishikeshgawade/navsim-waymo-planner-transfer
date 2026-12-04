#!/bin/bash
#SBATCH --job-name=e0_cache
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
# NAVSIM metric cache (needed for PDMS) on the navtest subset whose camera images we have. CPU only, no sensors read.
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1
cd $SLURM_SUBMIT_DIR
source greatlakes/navsim_env.sh
python scripts/make_navtest_subset.py --data $OPENSCENE_DATA_ROOT
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
  "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$PWD/configs/navsim]" \
  train_test_split=navtest_cam \
  worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=8 \
  cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache
echo "cached scenes: $(find $NAVSIM_EXP_ROOT/metric_cache -name '*.pkl*' | wc -l)"
