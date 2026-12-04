"""Run a CLOVER entry script unchanged, with timm's "timm/<name>" model-id prefix stripped (see src/planners/clover.py).
    python scripts/clover_launch.py $CLOVER/navsim/planning/script/run_pdm_score_multi_gpu.py <hydra overrides...>
Needs PYTHONPATH=$CLOVER:$CLOVER/nuplan-devkit so `navsim` resolves to CLOVER's copy.
If CLOVER_DUMP_TRAJ is set, the trajectories the official evaluation scores are also written there as
{token: (8, 3) poses} (a read-only hook on AgentLightningModule.predict_step_drivor; returned values unchanged),
for navtest ADE/FDE (scripts/e0_ade_from_traj.py). Single-process only (devices=1)."""
import atexit
import os
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.planners.clover import patch_timm  # noqa: E402

patch_timm()
dump = os.environ.get("CLOVER_DUMP_TRAJ")
if dump:
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    captured = {}
    orig = AgentLightningModule.predict_step_drivor

    def predict_step_drivor(self, batch, batch_idx):
        result = orig(self, batch, batch_idx)
        for tok, entry in result.items():
            captured[str(tok)] = np.asarray(entry["trajectory"].poses, dtype=np.float32)
        return result
    AgentLightningModule.predict_step_drivor = predict_step_drivor

    @atexit.register
    def _write():
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        with open(dump, "wb") as f:
            pickle.dump(captured, f)
        print(f"CLOVER_DUMP_TRAJ: {len(captured)} trajectories -> {dump}", flush=True)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
