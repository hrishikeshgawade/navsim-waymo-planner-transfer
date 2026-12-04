#!/bin/bash
#SBATCH --job-name=fpd
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
# FPD-Drive (base and/or pro): E0 = the release's own run_inference.py on the navtest camera subset (PDMS),
# E1 = our wrapper on the extracted WOD frames. Same metric cache as e0_score.
# CPU (default):  sbatch greatlakes/fpd.sbatch            ~8 s/frame -> slow, use VARIANTS=base and STEPS=e1 to fit
# GPU:            sbatch -p gpu --gres=gpu:1 greatlakes/fpd.sbatch    (BF16 as released; much faster; costs more)
# Options: VARIANTS="base pro"  STEPS="e0 e1"  BS=2 (inference batch; per-token seeded noise, so outputs do not depend on it)
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1
cd $SLURM_SUBMIT_DIR
source greatlakes/navsim_env.sh
VARIANTS=${VARIANTS:-base pro}; STEPS=${STEPS:-e0 e1}; BS=${BS:-2}  # batch 8 OOMs a 16 GB V100 (ViT attention)
U=$HOME/rob535/upstream; C=$HOME/rob535/checkpoints
DEV=cpu; command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && DEV=cuda
echo "device: $DEV  variants: $VARIANTS  steps: $STEPS"
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
for V in $VARIANTS; do
  if [[ " $STEPS " == *" e0 "* ]]; then
    echo "=== E0 FPD-Drive $V (navtest camera subset, official FPD-Drive evaluation)"
    python scripts/make_navtest_subset.py --data $OPENSCENE_DATA_ROOT
    NAVSIM_V1_ROOT=$U/DrivoR SCENE_FILTER_PATH=$PWD/configs/navsim/train_test_split/scene_filter/navtest_cam.yaml \
    METRIC_CACHE_PATH=$NAVSIM_EXP_ROOT/metric_cache BACKBONE_WEIGHTS=$C/dinov2_vits14_reg4/model.safetensors \
    CHECKPOINT_PATH=$C/fpd_drive/${V}_v1.pt OUTPUT_DIR=$NAVSIM_EXP_ROOT/fpd \
      python $U/FPD-Drive/run_inference.py --variant $V --benchmark v1 \
        evaluation.device=$DEV evaluation.batch_size=$BS evaluation.pdm_num_workers=8 evaluation.num_workers=4 evaluation.pin_memory=false
    R=$(ls -td $NAVSIM_EXP_ROOT/fpd/evaluations/fpd_drive_${V}_v1_* | head -1)
    mkdir -p results/e0 && cp $R/*.csv results/e0/pdms_fpd_$V.csv && cp $R/summary.json results/e0/fpd_${V}_summary.json
    cp $R/trajectories.pkl results/e0/fpd_${V}_trajectories.pkl
    python scripts/e0_ade_from_traj.py --pred fpd_$V=results/e0/fpd_${V}_trajectories.pkl --out results/e0
    python scripts/summarize_e0.py results/e0
  fi
  if [[ " $STEPS " == *" e1 "* ]]; then
    echo "=== E1 FPD-Drive $V (WOD-E2E val)"
    UPSTREAM_ROOT=$U python scripts/run_e1.py --data $WORK/extracted --ckpt-root $C --planners fpd_$V --batch $BS --out results/e1_fpd_$V
  fi
done
echo "Send back: results/e0/*fpd* and results/e1_fpd_*/ (numbers only)."
