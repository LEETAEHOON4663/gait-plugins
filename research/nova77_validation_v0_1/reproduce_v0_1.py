"""Recompute the experiment from authorized local data. See README for input layouts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "analysis"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "geometry", "full"])
    for flag in ("input-root", "gpjatk", "pilot-poses", "heldout-poses", "sabo", "output"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--toaga-tracks", type=Path, help="Also repeat the TOAGA native-extractor benchmark in full mode")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            env = "GAIT_RUN" if key == "output" else "GAIT_" + key.upper()
            os.environ[env] = str(value.expanduser().resolve())
    from paths_v0_1 import HUB, OUT, PREVIOUS, ROOT, STUDY
    from validate_nova77_direction_bias_v0_2 import read_clips, evaluate, SEQUENCES
    from validate_nova77_bias_controls_v0_2 import optical_controls
    from check_nova77_bias_transfer_v0_2 import focal_check
    from summarize_nova77_bias_v0_2 import main as summarize
    OUT.mkdir(parents=True, exist_ok=True)

    def run(script, *arguments):
        subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True)

    if args.stage in ("pilot", "full"):
        run(HERE/"analysis/evaluate_gpjatk_nova77_v0_2.py")
        run(HERE/"analysis/analyze_gpjatk_gait_v0_2.py")
        if args.stage == "pilot":
            return
    if args.stage == "full":
        ckpt = STUDY / "sample_data/model_zoo/kinect3d_models_to_share/v2/13/0.1/1/all/(0,0,0)/gait_feats_False/checkpoint_final.pt"
        if not ckpt.is_file():
            parser.error(f"Sabo checkpoint missing under {STUDY}. Use --sabo or the hub setup script.")
        PREVIOUS.mkdir(parents=True, exist_ok=True)
        run(HERE/"analysis/audit_gait_model_error_v0_2.py", HUB, STUDY, ckpt, "--device", args.device)
        run(HERE/"analysis/validate_koa_error_oof_v0_2.py", HUB)
        run(HERE/"analysis/summarize_gait_model_error_v0_2.py", HUB, STUDY, ckpt)
    clips = read_clips()
    offsets = evaluate(clips)
    optical_controls(clips)
    focal_check([c for c in clips if c.seq in SEQUENCES])
    if args.stage == "full":
        from validate_nova77_direction_bias_v0_2 import check_previous_injection, downstream
        from check_nova77_bias_transfer_v0_2 import clinical_check
        from validate_nova77_bias_controls_v0_2 import clinical_controls
        check_previous_injection(clips)
        downstream(clips, offsets)
        clinical_check()
        clinical_controls()
        if args.toaga_tracks:
            run(HUB/"scripts/toaga_compare.py", ROOT/"frame/TOAGA_c", args.toaga_tracks.resolve(), STUDY, PREVIOUS)
    summarize()
    print(f"Output directory: {OUT.parent}")


if __name__ == "__main__":
    main()
