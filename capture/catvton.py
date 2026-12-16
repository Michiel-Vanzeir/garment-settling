"""Run CatVTON on one pair and save the estimate of x0 at every denoising step.

    python capture/catvton.py stripe_01 09204_00 01474_00

CatVTON's pipeline has no per-step callback, so the loop below follows
CatVTONPipeline.__call__ (repos/CatVTON/model/pipeline.py) step by step.
"""
import sys

import torch
from PIL import Image
from tqdm import tqdm

from common import (DATA, ETA, ROOT, SEED, STEPS, decode, make_run_dir, parse_args, save_config, save_step,
                    to_pil, x0_estimate)

sys.path.insert(0, str(ROOT / "repos" / "CatVTON"))
from diffusers.utils.torch_utils import randn_tensor
from model.pipeline import CatVTONPipeline
from utils import compute_vae_encodings, prepare_image, prepare_mask_image

GUIDANCE = 2.5
WIDTH, HEIGHT = 384, 512
# person and garment latents are concatenated along the height, with the person on top
CONCAT_DIM = -2


def person_half(latents):
    return latents.chunk(2, dim=CONCAT_DIM)[0]


@torch.no_grad()
def run(pipeline, person, cloth, mask, out_dir):
    device, dtype = pipeline.device, pipeline.weight_dtype
    vae, unet, scheduler = pipeline.vae, pipeline.unet, pipeline.noise_scheduler
    generator = torch.Generator(device=device).manual_seed(SEED)

    image, condition_image, mask = pipeline.check_inputs(person, cloth, mask, WIDTH, HEIGHT)
    image = prepare_image(image).to(device, dtype=dtype)
    condition_image = prepare_image(condition_image).to(device, dtype=dtype)
    mask = prepare_mask_image(mask).to(device, dtype=dtype)

    masked_latent = compute_vae_encodings(image * (mask < 0.5), vae)
    condition_latent = compute_vae_encodings(condition_image, vae)
    mask_latent = torch.nn.functional.interpolate(mask, size=masked_latent.shape[-2:], mode="nearest")

    masked_latent_concat = torch.cat([masked_latent, condition_latent], dim=CONCAT_DIM)
    mask_latent_concat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=CONCAT_DIM)

    latents = randn_tensor(masked_latent_concat.shape, generator=generator, device=device, dtype=dtype)
    scheduler.set_timesteps(STEPS, device=device)
    latents = latents * scheduler.init_noise_sigma

    # classifier-free guidance: the unconditional branch gets an empty garment
    masked_latent_concat = torch.cat([
        torch.cat([masked_latent, torch.zeros_like(condition_latent)], dim=CONCAT_DIM),
        masked_latent_concat,
    ])
    mask_latent_concat = torch.cat([mask_latent_concat] * 2)
    step_kwargs = pipeline.prepare_extra_step_kwargs(generator, eta=ETA)

    timesteps = []
    for i, t in enumerate(tqdm(scheduler.timesteps, desc=out_dir.name)):
        model_input = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        unet_input = torch.cat([model_input, mask_latent_concat, masked_latent_concat], dim=1)
        noise_uncond, noise_cond = unet(unet_input, t.to(device), encoder_hidden_states=None,
                                        return_dict=False)[0].chunk(2)
        noise_pred = noise_uncond + GUIDANCE * (noise_cond - noise_uncond)

        step = scheduler.step(noise_pred, t, latents, **step_kwargs)
        x0 = x0_estimate(scheduler, step, noise_pred, t, latents, first=i == 0)
        save_step(out_dir, i, vae, person_half(latents), person_half(x0), dtype)
        latents = step.prev_sample
        timesteps.append(int(t))

    to_pil(decode(vae, person_half(latents), dtype))[0].save(out_dir / "final.png")
    return timesteps


if __name__ == "__main__":
    args = parse_args()
    person = DATA / "image" / f"{args.person}.jpg"
    cloth = DATA / "cloth" / f"{args.cloth}.jpg"
    mask = DATA / "agnostic-mask-catvton" / f"{args.person}.png"

    pipeline = CatVTONPipeline(
        base_ckpt="booksforcharlie/stable-diffusion-inpainting",
        attn_ckpt="zhengchong/CatVTON",
        attn_ckpt_version="vitonhd",
        weight_dtype=torch.bfloat16,
        device="cuda",
        skip_safety_check=True,
    )
    out_dir = make_run_dir("catvton", args.name)
    timesteps = run(pipeline, Image.open(person).convert("RGB"), Image.open(cloth).convert("RGB"),
                    Image.open(mask).convert("L"), out_dir)
    save_config(out_dir, model="CatVTON", guidance_scale=GUIDANCE, height=HEIGHT, width=WIDTH,
                inputs={"person": str(person), "cloth": str(cloth), "mask": str(mask)}, timesteps=timesteps)
