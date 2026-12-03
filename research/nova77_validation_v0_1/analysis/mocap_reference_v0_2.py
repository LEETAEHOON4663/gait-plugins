"""Load the GPJATK and Dual-System MoCap references used in the Nova-77 pilot."""
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from paths_v0_1 import ROOT, GP, PILOT, PREVIOUS, OUT, HUB, STUDY, HOLDOUT, HOLDOUT_POSES

SEQUENCES = ("p1s1", "p1s2", "p5s1", "p5s2", "p10s1", "p10s2", "p16s1", "p16s3")
CAMERAS = ("c1", "c2", "c3", "c4")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def trial(seq):
    index = (GP / "ListOfSequences.txt").read_text(encoding="latin-1")
    pattern = rf"\* {seq} -[^\r\n]*\s+start frame: (\d+), number of frames: (\d+), frames offset: (-?\d+), MoCap data: Yes"
    match = re.search(pattern, index)
    if match is None:
        raise ValueError(f"Missing synchronized trial metadata: {seq}")
    start, count, offset = map(int, match.groups())
    if offset != 0:
        raise ValueError(f"Pilot expects the documented zero-offset clips: {seq}")
    return start, count


def video(seq, cam):
    start, _ = trial(seq)
    return GP / "Sequences" / seq / "Images" / f"{cam}_{start:04}.avi"


def camera(seq, cam):
    path = GP / "Sequences" / seq / "Calibration" / f"{cam}.xml"
    xml = ElementTree.parse(path).getroot()
    ext = {k: float(v) for k, v in xml.find("Extrinsic").attrib.items()}
    intr = {k: float(v) for k, v in xml.find("Intrinsic").attrib.items()}
    geo = {k: float(v) for k, v in xml.find("Geometry").attrib.items()}
    rotation = Rotation.from_euler("xyz", [ext[key] for key in ("rx", "ry", "rz")]).as_matrix()
    translation_mm = np.array([ext[key] for key in ("tx", "ty", "tz")])
    return rotation, translation_mm, intr, geo


def reference(seq, labels, lag=0):
    import ezc3d

    start, count = trial(seq)
    path = GP / "Sequences" / seq / "MoCap" / f"{seq}.c3d"
    c3d = ezc3d.c3d(str(path))
    point = c3d["parameters"]["POINT"]
    if point["UNITS"]["value"][0].lower() != "mm" or point["RATE"]["value"][0] != 100:
        raise ValueError(f"Unexpected Vicon unit or rate for {seq}")
    indices = 4 * (np.arange(start, start + count) + lag) - c3d["header"]["points"]["first_frame"]
    points = c3d["data"]["points"]
    if min(indices) < 0 or max(indices) >= points.shape[-1]:
        raise ValueError(f"Vicon coverage outside C3D for {seq}")
    selected = [point["LABELS"]["value"].index(name) for name in labels]
    xyz = points[:3, selected, :][:, :, indices].transpose(2, 1, 0).copy()
    residuals = c3d["data"]["meta_points"]["residuals"][0, selected, :][:, indices].T
    xyz[(residuals < 0) | ~np.isfinite(xyz).all(axis=-1)] = np.nan
    return xyz



def ordered_mapping():
    mapping=read_json(Path(__file__).with_name("joint_map_v0_1.json"))
    points=mapping["points"]
    return [mapping["root"],*[p for p in points if p["primary"]],*[p for p in points if not p["primary"]]]

def project(xyz, calibration):
    rotation, translation, intr, geo = calibration
    pc = xyz @ rotation.T + translation
    with np.errstate(divide="ignore", invalid="ignore"):
        ideal = intr["focal"] * pc[..., :2] / pc[..., 2, None]
    ru = np.linalg.norm(ideal, axis=-1)
    rd = ru.copy()
    for _ in range(8):
        k = intr["kappa1"]
        rd -= (rd * (1 + k * rd**2) - ru) / (1 + 3 * k * rd**2)
    ratio = np.divide(rd, ru, out=np.ones_like(rd), where=ru > 0)
    distorted = ideal * ratio[..., None]
    pixels = distorted * [intr["sx"] / geo["dpx"], 1 / geo["dpy"]] + [intr["cx"], intr["cy"]]
    pixels[pc[..., 2] <= 0] = np.nan
    return pixels
