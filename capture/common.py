"""Shared by the three capture scripts."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "zalando-hd-resized" / "test"
OUTPUTS = ROOT / "outputs"

STEPS = 50
SEED = 42
ETA = 1.0


def parse_args():
    """The columns of pairs.txt without the category."""
    p = argparse.ArgumentParser()
    p.add_argument("name", help="name of the pair, e.g. stripe_01")
    p.add_argument("person", help="person image ID, e.g. 09204_00")
    p.add_argument("cloth", help="garment image ID, e.g. 01474_00")
    return p.parse_args()


def make_run_dir(model, name):
    out_dir = OUTPUTS / f"{model}_{name}"
    (out_dir / "frames_x0").mkdir(parents=True, exist_ok=True)
    (out_dir / "frames_zt").mkdir(exist_ok=True)
    return out_dir


def decode(vae, latents, dtype):
    """Latents to images in [0, 1]. The frames are not normalised one by one,
    the low contrast of the early estimates is part of what we look at."""
    latents = latents.to(vae.device, dtype=dtype)
    latents = 1 / vae.config.scaling_factor * latents
    image = vae.decode(latents).sample
    return (image / 2 + 0.5).clamp(0, 1)


def to_pil(images):
    arr = images.cpu().permute(0, 2, 3, 1).float().numpy()
    arr = (arr * 255).round().astype("uint8")
    return [Image.fromarray(a) for a in arr]


def x0_estimate(scheduler, step, noise_pred, t, latents, first):
    """The scheduler's estimate of x0. At the first step it is compared with
    x0 = (z_t - sqrt(1 - a_t) eps) / sqrt(a_t) and the formula is used if the two
    differ by more than 0.01. That happens for the two models that run in half
    precision (CatVTON by up to 0.42, OOTDiffusion 0.03), not for IDM-VTON."""
    x0 = step.pred_original_sample
    if not first:
        return x0
    alpha = scheduler.alphas_cumprod.to(latents.device)[t]
    formula = (latents - (1 - alpha).sqrt() * noise_pred) / alpha.sqrt()
    diff = (formula.float() - x0.float()).abs().max().item()
    print(f"step 0: formula and scheduler differ by at most {diff:.6f}")
    return x0 if diff <= 1e-2 else formula


def save_step(out_dir, i, vae, z_t, x0, dtype):
    """Decode the noisy latent and the estimate of x0 of step i and save both."""
    zt_img, x0_img = to_pil(decode(vae, torch.cat([z_t, x0], dim=0), dtype))
    zt_img.save(out_dir / "frames_zt" / f"step_{i:03d}.png")
    x0_img.save(out_dir / "frames_x0" / f"step_{i:03d}.png")


def save_config(out_dir, **config):
    """Written last, so a run dir with run_config.json is a finished run."""
    config = {"scheduler": "DDIMScheduler", "eta": ETA, "seed": SEED, "num_inference_steps": STEPS, **config}
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2))
