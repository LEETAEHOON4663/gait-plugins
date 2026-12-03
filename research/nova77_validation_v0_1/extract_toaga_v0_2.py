"""Run the complete, selected TOAGA_c batch on one local Nova-77 NIM."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import numpy as np

from extract_gpjatk_v0_2 import MAX_GAP, bouts, validate_pose
import os
import urllib.request
CORE, CONTEXT, MIN_INPUT = 480, 90, 8
from track_toaga_v0_2 import (
    DEST, FFMPEG, FPS, REPORT, ROOT, SELECTION, gpu_sample, load, measure,
    paths, sha, stop_at_signal, video_boxes, write,
)

CLIENT = Path(os.environ.get("GAIT_NIM_CLIENT", ROOT / "nim-clients/body-pose")).resolve()
CLIENT_PYTHON = Path(os.environ.get("GAIT_CLIENT_PYTHON", CLIENT / ".venv/bin/python")).expanduser().absolute()
NIM = os.environ.get("GAIT_NIM_CONTAINER", "body-pose-nim-wsl-v01")

def run_clip(work, cfr, start, stop, boxes):
    clip, labels, result = (work / name for name in ("clip.mp4", "boxes.txt", "poses.json"))
    length = stop - start
    encoded = max(MIN_INPUT, length)
    filters = f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS"
    if encoded > length:
        filters += ",tpad=stop_mode=clone:stop_duration=1"
    subprocess.run([str(FFMPEG), "-y", "-nostdin", "-loglevel", "error", "-i", str(cfr),
                    "-vf", filters, "-frames:v", str(encoded), "-an", "-c:v", "libx264",
                    "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(clip)], check=True)
    with labels.open("w") as stream:
        stream.write("1\n")
        for i in range(encoded):
            bbox = boxes[start + min(i, length - 1)]
            stream.write(" ".join(map(str, (i, 1, *bbox))) + "\n")
    command = [str(CLIENT_PYTHON), "scripts/body_pose.py", "--target",
               "127.0.0.1:8001", "--video-input", str(clip), "--bbox-input", str(labels),
               "--output", str(result), "--timeout", "900"]
    restarted = False
    for attempt in range(2):
        result.unlink(missing_ok=True)
        result.with_suffix(".json.partial").unlink(missing_ok=True)
        called = subprocess.run(command, cwd=CLIENT, capture_output=True, text=True, timeout=940)
        if not called.returncode:
            break
        if attempt:
            raise RuntimeError((called.stderr + called.stdout)[-1800:])
        print(f"Retry clip {start}:{stop}: {(called.stderr + called.stdout)[-500:]}", flush=True)
        ready(restart=True)
        restarted = True
    with result.open() as stream:
        rows = [json.loads(line) for line in stream]
    if [row["frame_id"] for row in rows] != list(range(encoded)):
        raise ValueError(f"Incomplete NIM timeline for {cfr.name} {start}:{stop}")
    return rows[:length], encoded, restarted


def ready(restart=False):
    if restart:
        subprocess.run(["docker","restart",NIM],check=True)
    deadline=time.monotonic()+300
    while time.monotonic()<deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/health/ready",timeout=3) as r:
                if r.status==200: return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError("NIM not ready")


def run_video(stem, meta, original, contributors):
    cfr = ROOT / meta["cfr"]
    chunks_path = REPORT / "nova77_chunks" / f"{stem}.json"
    output = DEST / f"{stem}.jsonl"
    partial = output.with_suffix(".tmp")
    results, chunks = {}, []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="toaga-c-nova-") as scratch:
        for group in bouts(original):
            first, last = group[0], group[-1]
            values = np.stack([original[i] for i in group])
            indices = np.arange(first, last+1)
            boxes = dict(zip(indices, np.rint(np.column_stack(
                [np.interp(indices, group, values[:, i]) for i in range(4)])).astype(int).tolist()))
            for core_start in range(first, last+1, CORE):
                core_stop = min(core_start + CORE, last+1)
                start, stop = max(first, core_start-CONTEXT), min(last+1, core_stop+CONTEXT)
                rows, encoded, restarted = run_clip(Path(scratch), cfr, start, stop, boxes)
                saved = 0
                for row in rows:
                    frame = start + row["frame_id"]
                    if core_start <= frame < core_stop and frame in original:
                        [pose] = row["detections"]
                        validate_pose(pose, original[frame], f"{stem}/{frame}")
                        results[frame] = [pose]
                        saved += 1
                chunks.append({"start": core_start, "stop": core_stop,
                               "input_start": start, "input_stop": stop, "encoded_frames": encoded,
                               "interpolated_input_frames": sum(i not in original for i in range(start, stop)),
                               "pose_frames": saved, "server_restarted": restarted})
                write(chunks_path, chunks)
                print(f"{stem} {core_start}:{core_stop} {saved} poses", flush=True)
    if results.keys() != original.keys():
        raise ValueError(f"NIM output and accepted boxes differ for {stem}")
    with partial.open("w") as stream:
        for i in range(meta["frames"]):
            row = {"frame_id": i, "time_ms": round(i*1000/FPS), "detections": results.get(i, [])}
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    partial.replace(output)
    return {"video": stem, "frames": meta["frames"], "pose_frames": len(results),
            "seconds": time.monotonic()-started, "status": "ok", "sha256": sha(output),
            "detector_id_frames": contributors}


def docker_state(field):
    return subprocess.check_output(["docker", "inspect", "--format", field, NIM],
                                   text=True, timeout=20).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="keep previously verified videos")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop_at_signal)
    manifest = paths()
    rules = load(SELECTION)
    if manifest.keys() != rules.keys():
        raise ValueError("Exactly one reviewed selection per input is required")
    original = {stem: video_boxes(stem, meta["frames"], rules[stem])
                for stem, meta in manifest.items()}
    write(REPORT / "participant_box_summary_v0_1.json",
          {stem: {"boxes": len(boxes), "detector_id_frames": ids}
           for stem, (boxes, ids) in original.items()})
    status_path = REPORT / "nova77_status_v0_1.json"
    statuses = load(status_path) if args.resume and status_path.exists() else {}
    for stem, status in statuses.items():
        if status["status"] == "ok" and sha(DEST/f"{stem}.jsonl") != status["sha256"]:
            raise ValueError(f"Cannot resume, saved output changed: {stem}")
    if DEST.exists() and not args.resume and any(DEST.glob("*.jsonl")):
        raise ValueError("Output already exists, use --resume for this run")
    pending = [stem for stem in manifest if statuses.get(stem, {}).get("status") != "ok"]
    if not pending:
        return
    DEST.mkdir(parents=True, exist_ok=True)
    (REPORT / "nova77_chunks").mkdir(exist_ok=True)

    mode = "nova77_resume" if args.resume else "nova77"
    with (REPORT / "nova77_worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if docker_state("{{.State.Status}}") not in {"created", "exited"}:
            raise RuntimeError("Expected the dedicated local NIM to be stopped at batch start")
        shutdown = {"before_start": gpu_sample(), "image": docker_state("{{.Config.Image}}")}
        shutdown_path = REPORT / f"{mode}_cleanup_v0_1.json"
        write(shutdown_path, shutdown)
        write(REPORT / "nova77_settings_v0_1.json",
              {"image": shutdown["image"], "busy_sample_interval_ms": 100, "core_frames": CORE,
               "context_frames": CONTEXT, "max_interpolated_gap": MAX_GAP, "min_input_frames": MIN_INPUT,
               "retained_frames": "reviewed detector boxes only", "local_tracking_id": 1})
        try:
            subprocess.run(["docker", "start", NIM], check=True, timeout=60)
            ready()
            with measure(mode):
                for stem in pending:
                    print(f"Starting {stem}", flush=True)
                    try:
                        statuses[stem] = run_video(stem, manifest[stem], *original[stem])
                    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                        statuses[stem] = {"video": stem, "status": "failed", "error": str(exc)}
                    write(status_path, statuses)
                    print(stem, statuses[stem]["status"], flush=True)
        finally:
            try:
                shutdown["before_stop"] = gpu_sample()
            finally:
                subprocess.run(["docker", "stop", "--time", "12", NIM], check=True, timeout=60)
            shutdown["state"] = docker_state("{{.State.Status}}")
            shutdown["after_stop"] = gpu_sample()
            write(shutdown_path, shutdown)
            if shutdown["state"] != "exited":
                raise RuntimeError("NIM did not stop at the end of the batch")
    if any(status["status"] != "ok" for status in statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
