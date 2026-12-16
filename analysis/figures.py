"""The figures of the paper, from scores.json and results/specificity.csv.

    python analysis/figures.py     # writes figures/*.pdf
"""
import csv
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from runs import MODELS, OUTPUTS, RESULTS, ROOT, all_runs, load_pairs, load_scores

OUT = ROOT / "figures"
TEXT_W, COL_W = 7.0, 3.35  # text and column width of the template in inches
COLORS = {"catvton": "#2563eb", "ootd": "#ea580c", "idm": "#16a34a"}
BAND_COLORS = {"coarse": "#1d4ed8", "mid": "#7c3aed", "fine": "#db2777"}
TITLES = {"pose": "Pose", "color": "Colour", "structure": "Structure",
          "texture": "Texture", "pattern": "Pattern", "stability": "Stability"}
GARMENT_AXES = ("color", "structure", "texture", "pattern")
# uniform garments first, then the repeating patterns
CATEGORIES = ("solid", "lettering", "graphic", "structural", "stripe", "floral", "dot", "check")

STRIP_STEPS = (1, 5, 10, 20, 30, 49)
APPENDIX_STEPS = (1, 5, 10, 20, 49)
APPENDIX_PAIRS = ("solid_02", "graphic_02", "structural_04", "dot_04", "check_02", "floral_02")

# stability and band progress have no value at the first step, which makes nanmean warn
warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6})


def plot_mean_std(ax, curves, color, label):
    curves = np.array(curves, dtype=np.float64)
    mean, std = np.nanmean(curves, 0), np.nanstd(curves, 0)
    x = np.arange(len(mean))
    ax.plot(x, mean, color=color, linewidth=1.1, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)


def curves_figure(scores):
    fig, axs = plt.subplots(2, 3, figsize=(TEXT_W, 3.6), sharex=True)
    for ax, (axis, title) in zip(axs.flat, TITLES.items()):
        for m, name in MODELS.items():
            plot_mean_std(ax, [s["curves"][axis] for r, s in scores.items() if r.model == m], COLORS[m], name)
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, linewidth=0.4)
    for ax in axs[1]:
        ax.set_xlabel("denoising step")
    for ax in axs[:, 0]:
        ax.set_ylabel("score (1 = final)")
    axs[1, 2].set_ylabel("score (1 = unchanged)")
    axs[0, 0].legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "curves_all.pdf")


def auc_figure(scores):
    fig, axs = plt.subplots(1, 4, figsize=(TEXT_W, 2.3), sharey=True)
    x = np.arange(len(CATEGORIES))
    for ax, axis in zip(axs, GARMENT_AXES):
        for i, (m, name) in enumerate(MODELS.items()):
            aucs = [[np.nanmean(s["curves"][axis]) for r, s in scores.items() if r.model == m and r.category == c]
                    for c in CATEGORIES]
            ax.errorbar(x + (i - 1) * 0.22, np.mean(aucs, 1), yerr=np.std(aucs, 1), fmt="o", color=COLORS[m],
                        label=name, markersize=2.8, elinewidth=0.6, capsize=0)
        ax.set_xticks(x)
        ax.set_xticklabels(CATEGORIES, rotation=60, ha="right")
        ax.set_xlim(-0.6, len(CATEGORIES) - 0.4)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(TITLES[axis])
        ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    axs[0].set_ylabel("trajectory AUC")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "summary_auc.pdf")


def band_figure(scores):
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_W, 1.9), sharey=True)
    for ax, (m, name) in zip(axs, MODELS.items()):
        for band, color in BAND_COLORS.items():
            plot_mean_std(ax, [s["bands"][band] for r, s in scores.items() if r.model == m], color, band)
        ax.set_title(name)
        ax.set_xlabel("denoising step")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, linewidth=0.4)
    axs[0].set_ylabel("band progress")
    axs[0].legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "band_progress.pdf")


def specificity_figure():
    labels = {"blur": "blur $\\sigma$", "color": "colour $\\Delta E$", "warp": "warp px (max)", "noise": "noise std"}
    target = {"blur": "texture", "color": "color", "warp": "structure"}
    rows = [r for r in csv.DictReader(open(RESULTS / "specificity.csv")) if r["perturbation"] in labels]
    drops = np.array([[float(r[a]) for a in GARMENT_AXES] for r in rows])

    fig, ax = plt.subplots(figsize=(COL_W, 3.0))
    ax.imshow(drops, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels([TITLES[a] for a in GARMENT_AXES])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{labels[r['perturbation']]} {float(r['strength']):g}" for r in rows])
    for i, r in enumerate(rows):
        for j, a in enumerate(GARMENT_AXES):
            ax.text(j, i, f"{drops[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if drops[i, j] > 0.5 else "black",
                    fontweight="bold" if target.get(r["perturbation"]) == a else "normal")
    for y in (2.5, 5.5, 8.5):
        ax.axhline(y, color="black", linewidth=0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "axis_specificity.pdf")


def show_frame(ax, model, pair, step):
    img = Image.open(OUTPUTS / f"{model}_{pair}" / "frames_x0" / f"step_{step:03d}.png").convert("RGB")
    ax.imshow(img.resize((192, 256), Image.LANCZOS))
    ax.set_xticks([])
    ax.set_yticks([])


def strip_figure(pair, filename):
    """The estimate of x0 at a few steps (columns) for every model (rows)."""
    fig, axs = plt.subplots(3, len(STRIP_STEPS), figsize=(COL_W, 2.42))
    for row, (m, name) in enumerate(MODELS.items()):
        for col, step in enumerate(STRIP_STEPS):
            show_frame(axs[row, col], m, pair, step)
            if row == 0:
                axs[row, col].set_title(f"step {step}", fontsize=6.5)
        axs[row, 0].set_ylabel(name, fontsize=6.5)
    fig.subplots_adjust(left=0.06, right=1, top=0.94, bottom=0, wspace=0.03, hspace=0.03)
    fig.savefig(OUT / filename, dpi=300)


def appendix_strip_figure():
    """Six pairs in two rows of three, each a small strip figure."""
    info = {name: (category, garment) for name, category, _, garment in load_pairs()}
    n = len(APPENDIX_STEPS)
    img_w = (TEXT_W - 0.25) / (3 * n)
    fig = plt.figure(figsize=(TEXT_W, 2 * (3 * img_w * 4 / 3 + 0.42)))
    outer = fig.add_gridspec(2, 3, left=0.025, right=1, top=0.94, bottom=0, wspace=0.05, hspace=0.22)
    for i, pair in enumerate(APPENDIX_PAIRS):
        inner = outer[i // 3, i % 3].subgridspec(3, n, wspace=0.03, hspace=0.03)
        for row, (m, name) in enumerate(MODELS.items()):
            for col, step in enumerate(APPENDIX_STEPS):
                ax = fig.add_subplot(inner[row, col])
                show_frame(ax, m, pair, step)
                if row == 0:
                    ax.set_title(f"step {step}", fontsize=6, pad=2)
                if col == 0 and i % 3 == 0:
                    ax.set_ylabel(name, fontsize=6)
                if row == 0 and col == 0:
                    category, garment = info[pair]
                    ax.text(0, 1.27, f"({'abcdef'[i]}) {category} (garment {garment.removesuffix('_00')})",
                            transform=ax.transAxes, fontsize=7, fontweight="bold")
    fig.savefig(OUT / "x0_strip_appendix.pdf", dpi=300)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    scores = {r: load_scores(r) for r in all_runs()}
    curves_figure(scores)
    auc_figure(scores)
    band_figure(scores)
    specificity_figure()
    strip_figure("stripe_01", "x0_strip.pdf")
    appendix_strip_figure()
