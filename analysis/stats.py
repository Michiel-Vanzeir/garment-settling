"""The statistics of Section 5, from the scores.json of every run.

    python analysis/stats.py > results/stats.txt
"""
from itertools import combinations

import numpy as np
from scipy.stats import kruskal, wilcoxon

from runs import MODELS, all_runs, load_pairs, load_scores

AXES = ("pose", "color", "structure", "texture", "pattern", "stability")
GARMENT_AXES = AXES[1:5]


def auc(curve):
    return float(np.nanmean(curve))


def settling_step(curve, threshold=0.9):
    """First step from which the curve stays at or above the threshold."""
    below = np.flatnonzero(np.asarray(curve) < threshold)
    return int(below[-1]) + 1 if len(below) else 0


def wilcoxon_p(x, y=0):
    d = np.asarray(x) - y
    return wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def compare_models(values):
    """Print the mean per model and the paired Wilcoxon test for each pair of
    models. values[model] holds one number per garment pair, in the same order."""
    print("    " + "   ".join(f"{MODELS[m]} {np.mean(v):.3f} ({np.std(v, ddof=1):.3f})" for m, v in values.items()))
    for a, b in combinations(values, 2):
        diff = np.mean(values[a] - values[b])
        print(f"    {MODELS[a]} vs {MODELS[b]}: mean difference {diff:+.3f}, p = {wilcoxon_p(values[a], values[b]):.2g}")


def per_model(runs, value):
    """value(run) for every run, as {model: array over pairs}."""
    order = [name for name, *_ in load_pairs()]
    out = {}
    for m in MODELS:
        by_pair = {r.pair: value(r) for r in runs if r.model == m}
        out[m] = np.array([by_pair[name] for name in order])
    return out


if __name__ == "__main__":
    runs = all_runs()
    scores = {r: load_scores(r) for r in runs}
    categories = [category for _, category, *_ in load_pairs()]

    print("Trajectory AUC: mean (std) over the 48 pairs, paired Wilcoxon between models")
    aucs = {}
    for axis in AXES:
        aucs[axis] = per_model(runs, lambda r: auc(scores[r]["curves"][axis]))
        print(f"  {axis}")
        compare_models(aucs[axis])

    print("\nSettling step: first step from which the score stays >= 0.9")
    for axis in AXES:
        print(f"  {axis}")
        compare_models(per_model(runs, lambda r: settling_step(scores[r]["curves"][axis])))

    print("\nAUC per category: mean over the six pairs, Kruskal-Wallis over the eight categories")
    for axis in GARMENT_AXES:
        for m in MODELS:
            groups = {}
            for category, value in zip(categories, aucs[axis][m]):
                groups.setdefault(category, []).append(value)
            means = "  ".join(f"{c} {np.mean(v):.3f}" for c, v in groups.items())
            print(f"  {axis:10}{MODELS[m]:13} p = {kruskal(*groups.values()).pvalue:.2g}   {means}")

    print("\nBand indices: difference between the AUC of two progress curves")
    for name, first, second in (("coarse-to-fine", "coarse", "fine"), ("luminance-before-chroma", "L", "chroma")):
        index = per_model(runs, lambda r: auc(scores[r]["bands"][first]) - auc(scores[r]["bands"][second]))
        print(f"  {name}")
        for m, v in index.items():
            print(f"    {MODELS[m]}: median {np.median(v):+.3f}, positive in {np.sum(v > 0)} of {len(v)} pairs, "
                  f"p = {wilcoxon_p(v):.2g} against zero")
        for a, b in combinations(index, 2):
            print(f"    {MODELS[a]} vs {MODELS[b]}: p = {wilcoxon_p(index[a], index[b]):.2g}")
