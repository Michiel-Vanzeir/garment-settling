"""Check that each axis reacts to the property it is named after (Figure 2).

The final image of every run is perturbed in one way at a known strength and
scored against the unperturbed image. The table gives the mean drop
(1 - score) of every axis.

    python analysis/validate_axes.py     # writes results/specificity.csv
"""
import csv

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates
from scipy.ndimage import shift as nd_shift
from skimage.color import lab2rgb, rgb2lab

import axes
from runs import RESULTS, all_runs, garment_mask, load_rgb

AXES = ("color", "structure", "texture", "pattern")


def blur(rgb, sigma, rng, mask):
    return axes.smooth(rgb, sigma)


def color_shift(rgb, delta_e, rng, mask):
    """Move (a, b) by delta_e in a random hue direction."""
    lab = rgb2lab(rgb)
    angle = rng.uniform(0, 2 * np.pi)
    lab[..., 1] += delta_e * np.cos(angle)
    lab[..., 2] += delta_e * np.sin(angle)
    return lab2rgb(lab)


def warp(rgb, max_px, rng, mask):
    """Smooth random displacement field with a maximum of max_px."""
    h, w = rgb.shape[:2]
    fields = []
    for _ in range(2):
        f = gaussian_filter(rng.standard_normal((h, w)), 25)
        fields.append(f / (np.abs(f).max() + 1e-8) * max_px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    coords = [yy + fields[0], xx + fields[1]]
    # cubic, because linear interpolation blurs and the texture axis would react to that
    return np.stack([map_coordinates(rgb[..., c], coords, order=3, mode="reflect") for c in range(3)], -1)


def noise(rgb, std, rng, mask):
    return rgb + rng.normal(0, std, rgb.shape).astype(np.float32)


def shift(rgb, px, rng, mask):
    """Translate by px in one of the four axis directions, without interpolation."""
    dy, dx = [(px, 0), (-px, 0), (0, px), (0, -px)][int(rng.integers(4))]
    return np.stack([nd_shift(rgb[..., c], (dy, dx), order=0, mode="nearest") for c in range(3)], -1)


def rotate(rgb, degrees, rng, mask):
    """Rotate about the centre of the garment mask, in a random direction."""
    theta = np.deg2rad(degrees * (1 if rng.random() < 0.5 else -1))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    ys, xs = np.where(mask)
    center = np.array([ys.mean(), xs.mean()])
    offset = center - rot @ center
    return np.stack([affine_transform(rgb[..., c], rot, offset=offset, order=3, mode="reflect") for c in range(3)], -1)


PERTURBATIONS = {
    "blur": (blur, (2, 4, 8)),             # sigma in px
    "color": (color_shift, (5, 10, 20)),   # Delta E
    "warp": (warp, (16, 32, 64)),          # px
    "noise": (noise, (0.05, 0.1, 0.2)),    # std on a 0-1 scale
    "shift": (shift, (2, 4, 8, 16)),       # px
    "rotation": (rotate, (5, 15, 90)),     # degrees
}

if __name__ == "__main__":
    # Shift and rotation were added after the submission. They draw from their own
    # generator so the first four perturbations stay exactly those of Figure 2.
    rng = np.random.default_rng(0)
    rng_added = np.random.default_rng(1)

    drops = {(name, s): [] for name, (_, strengths) in PERTURBATIONS.items() for s in strengths}
    runs = sorted(all_runs(), key=lambda r: r.dir.name)
    for i, run in enumerate(runs):
        mask = garment_mask(run)
        final = load_rgb(run.dir / "final.png")
        ref = axes.features(final, mask)
        for name, (perturb, strengths) in PERTURBATIONS.items():
            for s in strengths:
                r = rng_added if name in ("shift", "rotation") else rng
                img = np.clip(perturb(final, s, r, mask), 0, 1).astype(np.float32)
                scores = axes.scores(axes.features(img, mask), ref, mask)
                drops[(name, s)].append([1.0 - scores[a] for a in AXES])
        print(f"{i + 1}/{len(runs)} {run.dir.name}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "specificity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["perturbation", "strength", *AXES])
        for (name, s), d in drops.items():
            w.writerow([name, s] + [f"{x:.4f}" for x in np.mean(d, axis=0)])
