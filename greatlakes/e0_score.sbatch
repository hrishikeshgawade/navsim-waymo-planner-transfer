#!/bin/bash
#SBATCH --job-name=e0_score
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
# E0 on the navtest camera subset: official NAVSIM PDMS (run_pdm_score.py, unchanged) for 4 agents, then ADE/FDE +
# driving-command check with our metric code. Needs the metric cache from e0_cache.sbatch. CPU only.
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd $SLURM_SUBMIT_DIR
source greatlakes/navsim_env.sh
export CKPT_ROOT=$HOME/rob535/checkpoints
AGENTS=${AGENTS:-constant_velocity_agent,ctrv_agent,ltf_agent,tf_zero_agent}
SKIP_PDMS=${SKIP_PDMS:-0}   # 1 = only ADE/FDE + summary (PDMS csvs already in results/e0)
mkdir -p results/e0
for A in ${AGENTS//,/ }; do
  [ "$SKIP_PDMS" = 1 ] && break
  echo "=== PDMS: $A"
  python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
    "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$PWD/configs/navsim]" \
    train_test_split=navtest_cam agent=$A experiment_name=e0_$A \
    worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=8 \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache 2>&1 | grep -v -i warning | tail -n 12
  cp "$(ls -t $NAVSIM_EXP_ROOT/e0_$A/*/*.csv | head -1)" results/e0/pdms_$A.csv
done
echo "=== ADE/FDE + command check"
OMP_NUM_THREADS=8 python scripts/run_e0_ade.py --agents $AGENTS --out results/e0
python scripts/summarize_e0.py results/e0
echo "Send back: results/e0/ (csv + md files; public NAVSIM data, numbers only)."
