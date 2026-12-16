# When Is the Garment Settled?

Code for the paper "When Is the Garment Settled? A Trajectory Analysis of
Diffusion-Based Virtual Try-On" (Michiel Vanzeir and Tinne Tuytelaars,
VISAPP 2027).

We run CatVTON, OOTDiffusion and IDM-VTON on 48 VITON-HD test pairs, save the
model's estimate of the clean image at each of the 50 denoising steps, and
measure how close every estimate already is to the final image of the same
run: in pose, colour, structure, texture and pattern, and per
spatial-frequency band.

## Layout

    pairs.txt     the 48 pairs: name, category, person image ID, garment image ID
    capture/      one script per model, saves the estimate of x0 at every step (GPU)
    analysis/     scores, statistics and figures from the saved frames (CPU)
    cluster/      setup and HTCondor job files for the ESAT cluster

## Capturing the trajectories

`cluster/setup.sh` clones the three model repositories at fixed commits into
`repos/`, builds one Python environment per model, and downloads the weights
and the VITON-HD test split into `data/`. This takes about 70 GB.
`cluster/submit.sh` then submits the 144 runs and the analysis as one
HTCondor DAG. A single run without the cluster is

    python capture/catvton.py stripe_01 09204_00 01474_00

with the environment of that model. The arguments are a row of `pairs.txt`
without the category. A run writes `outputs/<model>_<pair>/` with
`frames_x0/step_000.png` to `step_049.png`, `final.png` and `run_config.json`.

All three models are sampled with DDIM, eta = 1, 50 steps and seed 42, each
with the guidance scale of its own repository (2.5 for CatVTON, 2.0 for the
other two). CatVTON needs a GPU with 8 GB, OOTDiffusion 8 GB and IDM-VTON 24 GB.

## Analysis

The analysis needs the packages in `requirements.txt`, and `outputs/` and
`data/` in this folder. From the root of the repository:

    python analysis/score_runs.py                      # per-step curves, saved as scores.json in every run
    python analysis/stats.py > results/stats.txt       # AUC, settling step, tests between models and categories
    python analysis/masks.py > results/masks.txt       # repainted region per model, AUC on the common region
    python analysis/validate_axes.py                   # perturbation test of the axes (Figure 2)
    python analysis/figures.py                         # the figures of the paper

`score_runs.py` runs OpenPose on every frame for the pose axis. It uses the
body model that comes with OOTDiffusion, so it needs `repos/OOTDiffusion` and
torch. The keypoints are cached in the run folder.

`analysis/axes.py` defines the colour, structure, texture and pattern scores
and `analysis/bands.py` the frequency bands. The plot labels in the paper were
enlarged after `figures.py` made the figures.
