"""Run a CLOVER entry script unchanged, with timm's "timm/<name>" model-id prefix stripped (see src/planners/clover.py).
    python scripts/clover_launch.py $CLOVER/navsim/planning/script/run_pdm_score_multi_gpu.py <hydra overrides...>
Needs PYTHONPATH=$CLOVER:$CLOVER/nuplan-devkit so `navsim` resolves to CLOVER's copy."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.planners.clover import patch_timm  # noqa: E402

patch_timm()
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
