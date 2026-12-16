"""Compute the per-step curves of every run and save them as <run>/scores.json.

    python analysis/score_runs.py [--jobs 4] [--force]
"""
import argparse
import json
from multiprocessing import Pool

from skimage.color import rgb2lab

import axes
import bands
import pose
from runs import all_runs, frame_paths, garment_mask, load_frames


def score(run):
    frames = load_frames(run)
    mask = garment_mask(run)
    curves = axes.curves(frames, mask)

    kp = pose.run_keypoints(run)
    curves["pose"] = [pose.pck(k, kp[-1]) for k in kp]

    result = {"curves": curves, "bands": bands.band_progress([rgb2lab(f) for f in frames], mask)}
    (run.dir / "scores.json").write_text(json.dumps(result))
    return run.dir.name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--force", action="store_true", help="also redo runs that already have scores.json")
    args = p.parse_args()

    todo = [r for r in all_runs() if args.force or not (r.dir / "scores.json").exists()]
    for r in todo:
        assert len(frame_paths(r)) == 50, f"{r.dir.name}: {len(frame_paths(r))} frames"
    with Pool(args.jobs) as pool:
        for i, name in enumerate(pool.imap_unordered(score, todo)):
            print(f"{i + 1}/{len(todo)} {name}", flush=True)
