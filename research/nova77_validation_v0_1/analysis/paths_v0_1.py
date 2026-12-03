"""Private inputs and generated outputs are separate from the published reference results."""
import os
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
HUB = EXPERIMENT.parents[1]
sys.path.insert(0, str(HUB))


def location(variable, fallback):
    return Path(os.environ.get(variable, fallback)).expanduser().resolve()


ROOT = location("GAIT_INPUT_ROOT", HUB / "data" / "nova77_full")
GP = location("GAIT_GPJATK", ROOT / "datasets" / "GPJATK")
PILOT = location("GAIT_PILOT_POSES", ROOT / "frame_reports" / "mocap_nova77_v0_1" / "gpjatk")
HOLDOUT_POSES = location("GAIT_HELDOUT_POSES", ROOT / "frame_reports" / "nova77_bias_validation_v0_1" / "heldout_pose")
STUDY = location("GAIT_SABO", HUB / "third_party" / "stgcn_parkinsonism_prediction")
RUN = location("GAIT_RUN", EXPERIMENT / "runs" / "local")
PREVIOUS = RUN / "model_pose_error"
OUT = RUN / "direction_bias"
HOLDOUT = ("p2s1","p4s2","p7s3","p8s4","p11s1","p13s2","p17s3","p19s4")
