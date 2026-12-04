#!/bin/bash
#SBATCH --job-name=clover
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.log
# CLOVER stage2 (release ckpt), FP32 as in the official eval.
# E0 = CLOVER's own run_pdm_score_multi_gpu.py, unchanged, with the overrides of its scripts/eval_multi_expert_navtest.sh,
#      on our navtest camera subset + our metric cache (CLOVER's pdm_score/pdm_scorer are identical to NAVSIM v1.1).
# E0 ADE/FDE = the same trajectories, captured by clover_launch.py, vs the logged future (scripts/e0_ade_from_traj.py).
# E1 = our wrapper (src/planners/clover.py) on the extracted WOD frames.
# CPU (default): sbatch greatlakes/clover.sbatch          (~6 s/frame measured on a dev CPU: ~2-3 h for both steps)
# GPU:           sbatch -p gpu --gres=gpu:1 greatlakes/clover.sbatch
# Options: STEPS="e0 e1"   BS=2 (inference batch; does not change outputs)
set -euo pipefail
. $HOME/rob535/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} HYDRA_FULL_ERROR=1
cd $SLURM_SUBMIT_DIR
source greatlakes/navsim_env.sh
STEPS=${STEPS:-e0 e1}; BS=${BS:-2}  # 8 risks OOM on a 16 GB V100 (same ViT as FPD-Drive)
U=$HOME/rob535/upstream; C=$HOME/rob535/checkpoints; CL=$U/CLOVER
ACC=cpu; command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && ACC=gpu
echo "accelerator: $ACC  steps: $STEPS"; sha256sum $C/clover/stage2.ckpt
WORK=${WORK:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/wod}
export CLOVER_IMAGE_BACKBONE_WEIGHTS=$C/dinov2_vits14_reg4/model.safetensors
if [[ " $STEPS " == *" e0 "* ]]; then
  echo "=== E0 CLOVER (navtest camera subset, official CLOVER evaluation)"
  python scripts/make_navtest_subset.py --data $OPENSCENE_DATA_ROOT
  PYTHONPATH=$CL:$CL/nuplan-devkit:$PWD NAVSIM_DEVKIT_ROOT=$CL SUBSCORE_PATH=$NAVSIM_EXP_ROOT/clover \
  CLOVER_DUMP_TRAJ=$PWD/results/e0/clover_trajectories.pkl \
    python scripts/clover_launch.py $CL/navsim/planning/script/run_pdm_score_multi_gpu.py \
    "hydra.searchpath=[file://$CL/navsim/planning/script/config/common,file://$PWD/configs/navsim]" \
    train_test_split=navtest_cam experiment_name=clover_navtest_cam \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache agent=clover agent.checkpoint_path=$C/clover/stage2.ckpt \
    agent.config.proposal_num=64 agent.config.refiner_ls_values=0.0 agent.config.image_backbone.focus_front_cam=false \
    agent.config.one_token_per_traj=true agent.config.refiner_num_heads=1 agent.config.tf_d_model=256 \
    agent.config.tf_d_ffn=1024 agent.config.area_pred=false agent.config.agent_pred=false agent.config.ref_num=4 \
    agent.config.noc=1 agent.config.dac=1 agent.config.ddc=0.0 agent.config.ttc=5 agent.config.ep=5 \
    agent.config.comfort=2 'agent.config.pseudo_expert_pkl=""' agent.config.long_trajectory_additional_poses=2 \
    dataloader.params.batch_size=$BS dataloader.params.num_workers=4 dataloader.params.pin_memory=false \
    +save_generated_trajectories=false +save_real_pdm_scores=false \
    +trainer.params.devices=1 trainer.params.accelerator=$ACC worker=sequential
  mkdir -p results/e0
  cp "$(ls -t $NAVSIM_EXP_ROOT/ke/clover_navtest_cam/*/*.csv | head -1)" results/e0/pdms_clover.csv
  echo "=== E0 CLOVER navtest ADE/FDE (from the trajectories the official evaluation scored)"
  python scripts/e0_ade_from_traj.py --pred clover=results/e0/clover_trajectories.pkl --out results/e0
  python scripts/summarize_e0.py results/e0
fi
if [[ " $STEPS " == *" e1 "* ]]; then
  echo "=== E1 CLOVER (WOD-E2E val)"
  UPSTREAM_ROOT=$U python scripts/run_e1.py --data $WORK/extracted --ckpt-root $C --planners clover --batch $BS --out results/e1_clover
fi
echo "Send back: results/e0/pdms_clover.csv, results/e0/e0_summary.md, results/e1_clover/ (numbers only)."
