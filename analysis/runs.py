"""Where the runs and the dataset live, and how to load them."""
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data" / "zalando-hd-resized" / "test"
RESULTS = ROOT / "results"

MODELS = {"catvton": "CatVTON", "ootd": "OOTDiffusion", "idm": "IDM-VTON"}
SIZE = (384, 512)  # (width, height) at which all models are compared

Run = namedtuple("Run", "model pair category person dir")


def load_pairs():
    """Rows of pairs.txt: (name, category, person, garment)."""
    lines = (ROOT / "pairs.txt").read_text().splitlines()
    return [line.split() for line in lines if line and not line.startswith("#")]


def all_runs():
    runs = []
    for model in MODELS:
        for name, category, person, _ in load_pairs():
            d = OUTPUTS / f"{model}_{name}"
            if (d / "run_config.json").exists():
                runs.append(Run(model, name, category, person, d))
    return runs


def load_rgb(path):
    img = Image.open(path).convert("RGB")
    if img.size != SIZE:
        img = img.resize(SIZE, Image.LANCZOS)
    return np.asarray(img).astype(np.float32) / 255.0


def load_mask(path):
    return np.asarray(Image.open(path).convert("L").resize(SIZE, Image.NEAREST)) > 127


def garment_mask(run):
    """The dataset's agnostic mask of the person. Scores of every model use this region."""
    return load_mask(DATA / "agnostic-mask" / f"{run.person}_mask.png")


def frame_paths(run):
    return sorted((run.dir / "frames_x0").glob("step_*.png"))


def load_frames(run):
    return [load_rgb(p) for p in frame_paths(run)]


def load_scores(run):
    return json.loads((run.dir / "scores.json").read_text())
