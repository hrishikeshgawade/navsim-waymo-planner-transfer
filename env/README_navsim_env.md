# NAVSIM env (inference only, CPU)
uv venv -p python3.11 venv_navsim && . venv_navsim/bin/activate
uv pip install torch==2.6.0 torchvision==0.21.0
uv pip install -r env/navsim_py311_freeze.txt   # pins from the working env
uv pip install --no-deps -e <upstream>/nuplan-devkit -e <upstream>/navsim   # navsim tag v1.1, nuplan-devkit tag nuplan-devkit-v1.2
# Why py3.11: navsim v1.1 uses chained @classmethod @property (navsim/common/enums.py), removed in Python 3.13.
# Upstream pins (torch 2.0.1, numpy 1.23) are not used; inference only.
