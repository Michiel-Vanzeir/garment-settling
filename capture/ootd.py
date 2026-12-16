"""Run OOTDiffusion (HD, upper body) on one pair and save the estimate of x0 at every denoising step.

    python capture/ootd.py stripe_01 09204_00 01474_00

The loop follows OotdPipeline.__call__ (repos/OOTDiffusion/ootd/pipelines_ootd/pipeline_ootd.py).
Two things differ from the upstream demo:
  - the sampler is DDIM with eta = 1 and 50 steps instead of UniPC, so all three
    models follow the same noise schedule;
  - the inpainting mask is built from the human parsing and keypoints that come
    with VITON-HD instead of running the parsing and OpenPose models again.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from common import (DATA, ETA, ROOT, SEED, STEPS, decode, make_run_dir, parse_args, save_config, save_step,
                    to_pil, x0_estimate)

OOTD = ROOT / "repos" / "OOTDiffusion"
sys.path.insert(0, str(OOTD))
# model_index.json of the checkpoint refers to "pipelines_ootd.*", so ootd/ itself has to be on the path too
sys.path.insert(0, str(OOTD / "ootd"))
from diffusers import AutoencoderKL, DDIMScheduler
from ootd.pipelines_ootd.pipeline_ootd import OotdPipeline
from ootd.pipelines_ootd.unet_garm_2d_condition import UNetGarm2DConditionModel
from ootd.pipelines_ootd.unet_vton_2d_condition import UNetVton2DConditionModel
from run.utils_ootd import get_mask_location
from transformers import AutoProcessor, CLIPVisionModelWithProjection

CHECKPOINT = OOTD / "checkpoints" / "ootd"
UNETS = CHECKPOINT / "ootd_hd" / "checkpoint-36000"
CLIP = OOTD / "checkpoints" / "clip-vit-large-patch14"
GUIDANCE = 2.0
DTYPE = torch.float16

# VITON-HD's image-parse-v3 uses the 20 LIP labels, get_mask_location expects the 18 ATR labels.
# Without this mapping the upper-clothes label is not found and the mask is only a sliver of the arms.
LIP_TO_ATR = np.zeros(256, dtype=np.uint8)
LIP_TO_ATR[:20] = [0, 1, 2, 0, 3, 4, 7, 4, 0, 6, 0, 17, 5, 11, 14, 15, 12, 13, 9, 10]


def build_mask(person_id, size):
    parse = Image.fromarray(LIP_TO_ATR[np.array(Image.open(DATA / "image-parse-v3" / f"{person_id}.png"))], mode="L")
    # get_mask_location works at 384x512, the dataset keypoints are at full resolution
    pose = json.loads((DATA / "openpose_json" / f"{person_id}_keypoints.json").read_text())
    kp = np.array(pose["people"][0]["pose_keypoints_2d"], dtype=np.float32).reshape(-1, 3)[:, :2]
    kp[:, 0] *= 384.0 / size[0]
    kp[:, 1] *= 512.0 / size[1]
    mask, mask_gray = get_mask_location("hd", "upper_body", parse, {"pose_keypoints_2d": kp[:18].tolist()})
    return mask.resize(size, Image.NEAREST), mask_gray.resize(size, Image.NEAREST)


def build_pipeline():
    vae = AutoencoderKL.from_pretrained(CHECKPOINT, subfolder="vae", torch_dtype=DTYPE)
    unet_garm = UNetGarm2DConditionModel.from_pretrained(UNETS, subfolder="unet_garm", torch_dtype=DTYPE,
                                                         use_safetensors=True)
    unet_vton = UNetVton2DConditionModel.from_pretrained(UNETS, subfolder="unet_vton", torch_dtype=DTYPE,
                                                         use_safetensors=True)
    pipe = OotdPipeline.from_pretrained(CHECKPOINT, unet_garm=unet_garm, unet_vton=unet_vton, vae=vae,
                                        torch_dtype=DTYPE, safety_checker=None,
                                        requires_safety_checker=False).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    # two 768x1024 decodes per step, this keeps them within 8 GB
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


@torch.no_grad()
def run(pipe, image_encoder, processor, cloth, masked_person, mask, person, out_dir):
    device = pipe._execution_device
    vae, scheduler = pipe.vae, pipe.scheduler
    pipe._image_guidance_scale = GUIDANCE
    generator = torch.Generator(device=device).manual_seed(SEED)

    # the CLIP embedding of the garment takes the place of the text prompt, as in inference_ootd_hd.py
    clip_image = processor(images=cloth, return_tensors="pt").to(device)
    clip_embeds = image_encoder(clip_image.data["pixel_values"]).image_embeds.unsqueeze(1)
    prompt_embeds = pipe.text_encoder(pipe.tokenizer(
        [""], max_length=2, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device))[0]
    prompt_embeds[:, 1:] = clip_embeds[:]
    prompt_embeds = pipe._encode_prompt(None, device, 1, True, None, prompt_embeds=prompt_embeds,
                                        negative_prompt_embeds=None)

    cloth_t = pipe.image_processor.preprocess(cloth)
    masked_person_t = pipe.image_processor.preprocess(masked_person)
    person_t = pipe.image_processor.preprocess(person)
    mask_arr = np.array(mask)
    mask_arr[mask_arr < 127] = 0
    mask_arr[mask_arr >= 127] = 255
    mask_t = torch.tensor(mask_arr) / 255
    mask_t = mask_t.reshape(-1, 1, mask_t.size(-2), mask_t.size(-1))

    scheduler.set_timesteps(STEPS, device=device)
    timesteps = scheduler.timesteps

    dtype = prompt_embeds.dtype
    garm_latents = pipe.prepare_garm_latents(cloth_t, 1, 1, dtype, device, True, generator)
    vton_latents, mask_latents, person_latents = pipe.prepare_vton_latents(
        masked_person_t, mask_t, person_t, 1, 1, dtype, device, True, generator)
    height, width = (s * pipe.vae_scale_factor for s in vton_latents.shape[-2:])
    latents = pipe.prepare_latents(1, vae.config.latent_channels, height, width, dtype, device, generator)
    noise = latents.clone()
    step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta=ETA)

    # the garment features are computed once on the clean garment latent and reused at every step
    _, garm_features = pipe.unet_garm(garm_latents, 0, encoder_hidden_states=prompt_embeds, return_dict=False)

    for i, t in enumerate(tqdm(timesteps, desc=out_dir.name)):
        model_input = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        model_input = torch.cat([model_input, vton_latents], dim=1)
        noise_pred = pipe.unet_vton(model_input, garm_features.copy(), t, encoder_hidden_states=prompt_embeds,
                                    return_dict=False)[0]
        noise_image, noise_text = noise_pred.chunk(2)
        noise_pred = noise_text + GUIDANCE * (noise_image - noise_text)

        step = scheduler.step(noise_pred, t, latents, **step_kwargs)
        x0 = x0_estimate(scheduler, step, noise_pred, t, latents, first=i == 0)
        save_step(out_dir, i, vae, latents, x0, DTYPE)
        latents = step.prev_sample

        # outside the mask the latent is set back to the original image, noised to the level of the next step
        known = person_latents * vae.config.scaling_factor
        if i < len(timesteps) - 1:
            known = scheduler.add_noise(known, noise, torch.tensor([timesteps[i + 1]]))
        latents = (1 - mask_latents) * known + mask_latents * latents

    to_pil(decode(vae, latents, DTYPE))[0].save(out_dir / "final.png")
    return [int(t) for t in timesteps]


if __name__ == "__main__":
    args = parse_args()
    person_path = DATA / "image" / f"{args.person}.jpg"
    cloth_path = DATA / "cloth" / f"{args.cloth}.jpg"
    person = Image.open(person_path).convert("RGB")
    cloth = Image.open(cloth_path).convert("RGB")

    out_dir = make_run_dir("ootd", args.name)
    mask, mask_gray = build_mask(args.person, person.size)
    masked_person = Image.composite(mask_gray, person, mask)
    mask.save(out_dir / "mask.png")

    pipe = build_pipeline()
    processor = AutoProcessor.from_pretrained(CLIP)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(CLIP, torch_dtype=DTYPE).to("cuda")

    timesteps = run(pipe, image_encoder, processor, cloth, masked_person, mask, person, out_dir)
    save_config(out_dir, model="OOTDiffusion-HD", guidance_scale=GUIDANCE, height=1024, width=768,
                inputs={"person": str(person_path), "cloth": str(cloth_path)}, timesteps=timesteps)
