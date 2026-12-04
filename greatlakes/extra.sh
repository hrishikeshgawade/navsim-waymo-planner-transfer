#!/bin/bash
# Adds NAVSIM's straight-line baseline + seeds 1 and 2 of LTF and TF-zero.
# Downloads 4 checkpoints (~2.6 GB, to ~/rob535/checkpoints), checks them against the SHA256 that Hugging Face
# publishes for each file, then queues one E1 job with all planners. It starts after any running wod_e1 job.
set -euo pipefail
cd "$(dirname "$0")/.."
C=$HOME/rob535/checkpoints
HF=https://huggingface.co/autonomousvision/navsim_baselines/resolve/main
for f in ltf/ltf_seed_1.ckpt ltf/ltf_seed_2.ckpt transfuser/transfuser_seed_1.ckpt transfuser/transfuser_seed_2.ckpt; do
  [ -f $C/$f ] || curl -fL --retry 4 -o $C/$f $HF/$f
done
( cd $C && sha256sum -c <<SUMS
4802deb7e579e025295051f91a0f1cb45e69319139465521e29617c5358a2f70  ltf/ltf_seed_1.ckpt
47c82b97767b19b0da06abc0b220b6671d7adcee8bfab6383d40f82491fdefa8  ltf/ltf_seed_2.ckpt
cea40f12ad637ae2abba0a131e57a4ef97661c9aeed50a7d9824756ee513c145  transfuser/transfuser_seed_1.ckpt
ac39bc3c3161df2b816a56bc5c937b845940f7208e4357b0505034aafe0815cc  transfuser/transfuser_seed_2.ckpt
SUMS
)
DEP=$(squeue -u $USER -h -n wod_e1 -o %i | paste -sd: -)
ALL=const_vel_straight,const_vel,ltf,ltf_s1,ltf_s2,tf_zero,tf_zero_s1,tf_zero_s2
J=$(PLANNERS=$ALL OUT=results/e1_full sbatch --parsable ${DEP:+--dependency=afterany:$DEP} --export=ALL greatlakes/e1.sbatch)
echo "queued full E1 job $J (planners: $ALL) ${DEP:+after job(s) $DEP}. Results -> results/e1_full/"
