"""How much of the scored region each model repaints, and the AUC comparison
on the pixels that are scored and repainted by all three models.

    python analysis/masks.py [--jobs 4] > results/masks.txt

Each model inpaints its own region: CatVTON the mask in agnostic-mask-catvton/,
OOTDiffusion the mask it builds from the human parsing (saved as <run>/mask.png)
and IDM-VTON the dataset's agnostic mask, which is also the scored region.
"""
import argparse
from multiprocessing import Pool

import numpy as np

import axes
from runs import DATA, MODELS, all_runs, garment_mask, load_frames, load_mask
from stats import auc, compare_models, per_model


def repaint_mask(run):
    if run.model == "catvton":
        return load_mask(DATA / "agnostic-mask-catvton" / f"{run.person}.png")
    return load_mask(run.dir / "mask.png")


def rescore(pair_runs):
    """The three runs of one garment pair, scored on the common region."""
    scored = garment_mask(pair_runs[0])
    masks = [repaint_mask(r) for r in pair_runs]
    common = scored & masks[0] & masks[1] & masks[2]
    out = {}
    for run, mask in zip(pair_runs, masks):
        curves = axes.curves(load_frames(run), common)
        out[run] = {"repainted": (mask & scored).sum() / scored.sum(),
                    "outside": (mask & ~scored).sum() / mask.sum(),
                    "auc": {k: auc(v) for k, v in curves.items()}}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    runs = all_runs()
    by_pair = {}
    for r in runs:
        by_pair.setdefault(r.pair, []).append(r)
    results = {}
    with Pool(args.jobs) as pool:
        for res in pool.imap_unordered(rescore, by_pair.values()):
            results.update(res)

    print("Share of the scored region that the model repaints / share of its repainted region outside the scored one")
    for m in MODELS:
        inside = [v["repainted"] for r, v in results.items() if r.model == m]
        outside = [v["outside"] for r, v in results.items() if r.model == m]
        print(f"  {MODELS[m]:13} {np.mean(inside):.3f} (min {np.min(inside):.3f})   {np.mean(outside):.3f}")

    print("\nTrajectory AUC on the pixels that all three models repaint")
    for axis in ("color", "structure", "texture", "pattern", "stability"):
        print(f"  {axis}")
        compare_models(per_model(runs, lambda r: results[r]["auc"][axis]))
