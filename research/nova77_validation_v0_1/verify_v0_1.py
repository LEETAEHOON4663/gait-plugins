"""Check published research tables with Python's standard library and optionally compare a rerun."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

PUBLISHED = Path(__file__).resolve().parent / "published"
GEOMETRY = ["correction_summary", "view_summary", "signed_bias_by_joint", "signed_bias_by_view"]
CLINICAL = ["summary", "clinical_stress_auc", "koa_oof_summary"]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(ref, actual, path):
    if isinstance(ref, dict):
        require(isinstance(actual, dict) and ref.keys() == actual.keys(), f"{path}: keys differ")
        for key in ref:
            compare(ref[key], actual[key], f"{path}/{key}")
    elif isinstance(ref, list):
        require(isinstance(actual, list) and len(ref) == len(actual), f"{path}: length differs")
        for i, (a, b) in enumerate(zip(ref, actual)):
            compare(a, b, f"{path}/{i}")
    elif ref != actual:
        if isinstance(ref, bool) or ref is None or isinstance(actual, bool) or actual is None:
            raise ValueError(f"{path}: {ref} != {actual}")
        try:
            a, b = float(ref), float(actual)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: {ref} != {actual}") from None
        require(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6), f"{path}: {a} != {b}")


def by_camera(source):
    rows = table(source / "shape_controls_v0_1.csv")
    output = []
    for camera in sorted({r["camera"] for r in rows}):
        for method in ("raw", "shared_only", "joint_only", "full"):
            group = [r for r in rows if r["method"] == method and r["camera"] == camera]
            require(len({r["subject"] for r in group}) == len(group) == 8, "Expected eight held-out walkers")
            out = dict(camera=camera, method=method, walks=len(group))
            for k in ("mpjpe", "shape_mpjpe", "centroid_mse", "shape_mse", "total_mse",
                      "distance_matrix_mae", "velocity_mae_mm_s"):
                out[k] = mean(float(r[k]) for r in group)
            output.append(out)
    return output


def quick():
    rows = table(PUBLISHED / "heldout_camera_controls_v0_1.csv")
    summary = {r["method"]: r for r in table(PUBLISHED / "correction_summary_v0_1.csv")
               if r["split"] == "heldout"}
    def average(method, field):
        group = [r for r in rows if r["method"] == method]
        require(len(group) == 4 and sum(int(r["walks"]) for r in group) == 32, "Unexpected held-out count")
        return mean(float(r[field]) for r in group)
    for method, name in (("raw", "raw"), ("full", "azimuth")):
        compare(summary[name]["mpjpe"], average(method, "mpjpe"), name)
    centroid = average("raw", "centroid_mse") - average("full", "centroid_mse")
    total = average("raw", "total_mse") - average("full", "total_mse")
    compare(91.6, round(100 * centroid / total, 1), "centroid fraction (%)")
    clinical = table(PUBLISHED / "clinical_crossed_summary_v0_1.csv")
    require(len(clinical) == 4, "Expected four train/test combinations")
    for r in clinical:
        require(int(r["people"]) == 95, "Expected 95 participants")
        for group, n in (("KOA", 50), ("NM", 30), ("PD", 15)):
            require(sum(int(r[group + "_" + c]) for c in ("positive", "negative", "indeterminate")) == n,
                    f"Incorrect denominator for {group}")
    toaga = read_json(PUBLISHED / "toaga_compare.json")
    require((toaga["matched"], toaga["usable"]) == (61, 72), "Unexpected TOAGA denominator")
    print(f"Held-out pelvis-relative MPJPE {average('raw','mpjpe'):.1f} -> {average('full','mpjpe'):.1f} mm")
    print(f"Centroid share {100*centroid/total:.1f}%. KOA OOF 95 people. TOAGA {61/72:.2%} matched.")


def verify_run(run, stage, toaga):
    pilot, geo, model = run / "pilot", run / "direction_bias", run / "model_pose_error"
    checks = []
    if stage in ("pilot", "full"):
        checks.append(("pilot_conditions_v0_1.json", read_json(pilot/"metrics_v0_1.json")["conditions"]))
        checks.append(("feature_errors_v0_1.csv", table(pilot/"gait_features_v0_1/feature_errors_v0_1.csv")))
    if stage in ("geometry", "full"):
        for stem in GEOMETRY:
            name = stem + "_v0_1.csv"
            checks.append((name, table(geo / name)))
        checks.append(("heldout_camera_controls_v0_1.csv", by_camera(geo)))
        for name in ("bias_coefficients_v0_1.json", "yaw_permutation_v0_1.json"):
            checks.append((name, read_json(geo / name)))
    if stage == "full":
        for directory, stems in ((model, CLINICAL), (geo, ("model_summary", "clinical_crossed_summary"))):
            for stem in stems:
                name = stem + "_v0_1.csv"
                checks.append((name, table(directory / name)))
        replay = table(geo / "prior_injection_replay_v0_1.csv")
        require(len(replay) == 1416 and max(float(r["abs_score_diff"]) for r in replay) < 1e-6,
                "KOA signed perturbation replay differs")
        if toaga:
            checks.append(("toaga_compare.json", read_json(model / "toaga_compare.json")))
    for name, observed in checks:
        expected = (read_json if name.endswith(".json") else table)(PUBLISHED / name)
        compare(expected, observed, name)
    print(f"{len(checks)} published tables and parameter files match the {stage} rerun.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage", choices=("pilot", "geometry", "full"), default="full")
    parser.add_argument("--toaga", action="store_true", help="Include optional TOAGA in full rerun checks")
    args = parser.parse_args()
    if args.toaga and (not args.run or args.stage != "full"):
        parser.error("--toaga needs --run and --stage full")
    quick()
    if args.run:
        verify_run(args.run, args.stage, args.toaga)
