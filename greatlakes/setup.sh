#!/bin/bash
# One-time setup on a Great Lakes LOGIN node. Run from the repo root:  bash greatlakes/setup.sh
# Everything heavy (venv, checkpoints) goes in /home to keep the shared scratch file count low.
set -euo pipefail
REPO=$(pwd)
BASE=$HOME/rob535
mkdir -p $BASE/upstream $BASE/checkpoints

# 1) uv + Python 3.11 (NAVSIM v1.1 breaks on 3.13)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d $BASE/venv ] || uv venv -p 3.11 $BASE/venv
. $BASE/venv/bin/activate

# 2) Upstream code at the pinned tags (no edits)
[ -d $BASE/upstream/navsim ] || git clone -q --depth 1 -b v1.1 https://github.com/autonomousvision/navsim.git $BASE/upstream/navsim
[ -d $BASE/upstream/nuplan-devkit ] || git clone -q --depth 1 -b nuplan-devkit-v1.2 https://github.com/motional/nuplan-devkit.git $BASE/upstream/nuplan-devkit

# 3) Python packages (same pins as the env that was tested)
grep -v '^-e ' env/navsim_py311_freeze.txt > /tmp/req_$USER.txt
uv pip install -q -r /tmp/req_$USER.txt
uv pip install -q --no-deps -e $BASE/upstream/nuplan-devkit -e $BASE/upstream/navsim
uv pip install -q pandas pyarrow tabulate pillow protobuf

# 4) Checkpoints (public, Hugging Face) + SHA256 check
dl() { [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL --retry 4 -o "$2" "$1"; }; }
HF=https://huggingface.co/autonomousvision/navsim_baselines/resolve/main
dl $HF/ltf/ltf_seed_0.ckpt $BASE/checkpoints/ltf/ltf_seed_0.ckpt
dl $HF/transfuser/transfuser_seed_0.ckpt $BASE/checkpoints/transfuser/transfuser_seed_0.ckpt
( cd $BASE/checkpoints && sha256sum -c <<SUMS
d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d  ltf/ltf_seed_0.ckpt
cfe7e2410a3409b3291e20b6b765e6b1a53cccd7ba5471f17dd0acb00e38faf3  transfuser/transfuser_seed_0.ckpt
SUMS
)

# 5) Google Cloud CLI for the Waymo bucket
if ! command -v gcloud >/dev/null && [ ! -x $HOME/google-cloud-sdk/bin/gcloud ]; then
  curl -fsSL https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz | tar -xz -C $HOME
fi
export PATH=$HOME/google-cloud-sdk/bin:$PATH

# 6) Quick self-test: the models load and run on CPU (no Waymo data needed)
python -c "import sys; sys.path.insert(0,'$REPO'); from scripts.run_e1 import build_planner; from pathlib import Path; \
[build_planner(n, Path('$BASE/checkpoints')) for n in ('ltf','tf_zero')]; print('SETUP OK: LTF and TF-zero load')"
echo
echo "Next, once:   $HOME/google-cloud-sdk/bin/gcloud auth login --no-launch-browser   (your Waymo-approved Google account)"
echo "Then:         bash greatlakes/submit.sh"
