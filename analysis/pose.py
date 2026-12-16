"""Pose axis: OpenPose keypoints of a frame against those of the final frame.

Uses the 18-keypoint body model that ships with OOTDiffusion
(repos/OOTDiffusion/preprocess/openpose). Keypoints are stored as
(x / H, y / H, confidence), NaN where a keypoint is not found. Dividing both
coordinates by the height keeps distances comparable between 384x512 and
768x1024 frames.
"""
import json
import sys

import numpy as np
from PIL import Image

from runs import ROOT, frame_paths

OPENPOSE_DIR = ROOT / "repos" / "OOTDiffusion" / "preprocess" / "openpose"
WEIGHTS = ROOT / "repos" / "OOTDiffusion" / "checkpoints" / "openpose" / "ckpts" / "body_pose_model.pth"

NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP = 1, 2, 5, 8, 11
PCK_THRESHOLDS = (0.05, 0.1, 0.2)  # fractions of the torso length

body = None


def detect(path):
    """(18, 3) keypoints of the most complete person in the image."""
    global body
    if body is None:
        sys.path.insert(0, str(OPENPOSE_DIR))
        from annotator.openpose.body import Body
        body = Body(str(WEIGHTS))

    rgb = np.asarray(Image.open(path).convert("RGB"))
    candidate, subset = body(rgb[:, :, ::-1].copy())  # expects BGR
    kp = np.full((18, 3), np.nan)
    kp[:, 2] = 0.0
    if len(subset) == 0:
        return kp
    # the last two columns of subset are the total score and the number of keypoints
    person = subset[np.lexsort((subset[:, -2], subset[:, -1]))[-1]]
    h = rgb.shape[0]
    for k in range(18):
        idx = int(person[k])
        if idx >= 0:
            x, y, conf = candidate[idx][:3]
            kp[k] = (x / h, y / h, conf)
    return kp


def torso_length(kp):
    """Neck to mid-hip, or 1.5 times the shoulder width if no hip is visible."""
    hips = kp[[R_HIP, L_HIP], :2]
    hips = hips[~np.isnan(hips[:, 0])]
    if not np.isnan(kp[NECK, 0]) and len(hips):
        return float(np.linalg.norm(kp[NECK, :2] - hips.mean(axis=0)))
    if not np.isnan(kp[R_SHOULDER, 0]) and not np.isnan(kp[L_SHOULDER, 0]):
        return 1.5 * float(np.linalg.norm(kp[R_SHOULDER, :2] - kp[L_SHOULDER, :2]))
    return float("nan")


def pck(kp, ref):
    """Share of the keypoints of ref that kp has within a tolerance, averaged
    over PCK_THRESHOLDS. A keypoint that kp misses counts as wrong."""
    in_ref = ~np.isnan(ref[:, 0])
    scale = torso_length(ref)
    if not in_ref.any() or not np.isfinite(scale) or scale <= 0:
        return float("nan")
    err = np.full(18, np.inf)
    both = in_ref & ~np.isnan(kp[:, 0])
    err[both] = np.linalg.norm(kp[both, :2] - ref[both, :2], axis=1) / scale
    return float(np.mean([(err[in_ref] <= t).mean() for t in PCK_THRESHOLDS]))


def run_keypoints(run):
    """Keypoints of every frame of a run, cached in <run>/pose_keypoints.json
    because detection is slow on a CPU."""
    cache = run.dir / "pose_keypoints.json"
    paths = frame_paths(run)
    names = [p.name for p in paths]
    if cache.exists():
        data = json.loads(cache.read_text())
        if data["frames"] == names:
            return np.array(data["keypoints"], dtype=np.float64)
    kp = np.stack([detect(p) for p in paths])
    cache.write_text(json.dumps({"frames": names, "keypoints": kp.tolist()}))
    return kp
