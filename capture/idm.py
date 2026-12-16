"""Run IDM-VTON on one pair and save the estimate of x0 at every denoising step.

    python capture/idm.py stripe_01 09204_00 01474_00

The pipeline's own loop is used (repos/IDM-VTON/src/tryon_pipeline.py) and only
scheduler.step is wrapped: it receives the noise prediction, the timestep and
the noisy latent, which is all that is needed to save the estimate of x0.
Inputs and captions follow upstream's inference.py for VITON-HD. The sampler is
DDIM with eta = 1 and 50 steps instead of the default DDPM with 30 steps.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from common import (DATA, ETA, ROOT, SEED, STEPS, decode, make_run_dir, parse_args, save_config, save_step,
                    to_pil, x0_estimate)

IDM = ROOT / "repos" / "IDM-VTON"
sys.path.insert(0, str(IDM))
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler
from huggingface_hub import snapshot_download
from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
from src.unet_hacked_garmnet import UNet2DConditionModel as GarmentUNet
from src.unet_hacked_tryon import UNet2DConditionModel
from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection,
                          CLIPVisionModelWithProjection)

GUIDANCE = 2.0
WIDTH, HEIGHT = 768, 1024
NEGATIVE_PROMPT = "monochrome, lowres, bad anatomy, worst quality, low quality"


def garment_caption(cloth_name):
    """The tags of the garment (sleeve length, neckline, item) as upstream's test dataset joins them."""
    tagged = json.loads((IDM / "vitonhd_test_tagged.json").read_text())
    for entries in tagged.values():
        for entry in entries:
            if entry["file_name"] != cloth_name:
                continue
            caption = ""
            for wanted in ("sleeveLength", "neckLine", "item"):
                for tag in entry["tag_info"]:
                    if tag["tag_name"] == wanted and tag["tag_category"] is not None:
                        caption += tag["tag_category"] + " "
            return caption
    return "shirts"


class CaptureStep:
    """Stands in for scheduler.step and saves z_t and the estimate of x0 of every step."""

    def __init__(self, scheduler, vae, out_dir):
        self.scheduler = scheduler
        self.step = scheduler.step
        self.vae = vae
        self.out_dir = out_dir
        self.timesteps = []
        self.progress = tqdm(total=STEPS, desc=out_dir.name)

    # the pipeline looks at this signature to decide whether to pass eta and generator
    def __call__(self, model_output, timestep, sample, eta=0.0, use_clipped_model_output=False,
                 generator=None, variance_noise=None, return_dict=True):
        out = self.step(model_output, timestep, sample, eta=eta, use_clipped_model_output=use_clipped_model_output,
                        generator=generator, variance_noise=variance_noise, return_dict=True)
        i = len(self.timesteps)
        x0 = x0_estimate(self.scheduler, out, model_output, timestep, sample, first=i == 0)
        # the VAE stays in fp32: the early estimates are far outside the range it is fp16-safe for
        with torch.autocast("cuda", enabled=False):
            save_step(self.out_dir, i, self.vae, sample, x0, torch.float32)
        self.timesteps.append(int(timestep))
        self.latents = out.prev_sample
        self.progress.update()
        return out if return_dict else (out.prev_sample,)


def build_pipeline():
    # a local path, because diffusers 0.25 calls the Hub for a repo id even with HF_HUB_OFFLINE=1
    model_dir = snapshot_download("yisol/IDM-VTON", local_files_only=True)
    half = {"torch_dtype": torch.float16}
    unet = UNet2DConditionModel.from_pretrained(model_dir, subfolder="unet", **half)
    unet_encoder = GarmentUNet.from_pretrained(model_dir, subfolder="unet_encoder", **half)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(model_dir, subfolder="image_encoder", **half)
    text_encoder = CLIPTextModel.from_pretrained(model_dir, subfolder="text_encoder", **half)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_dir, subfolder="text_encoder_2", **half)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer", use_fast=False)
    tokenizer_2 = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer_2", use_fast=False)
    vae = AutoencoderKL.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
    scheduler = DDIMScheduler.from_config(DDPMScheduler.from_pretrained(model_dir, subfolder="scheduler").config)

    for model in (unet, unet_encoder, image_encoder, text_encoder, text_encoder_2, vae):
        model.requires_grad_(False)
        model.eval()

    pipe = TryonPipeline.from_pretrained(
        model_dir, unet=unet, vae=vae, feature_extractor=CLIPImageProcessor(), text_encoder=text_encoder,
        text_encoder_2=text_encoder_2, tokenizer=tokenizer, tokenizer_2=tokenizer_2, scheduler=scheduler,
        image_encoder=image_encoder, unet_encoder=unet_encoder, **half).to("cuda")
    pipe.vae.to(torch.float32)  # from_pretrained cast it to fp16
    pipe.vae.enable_slicing()
    return pipe


@torch.no_grad()
def run(pipe, person, cloth, mask, densepose, caption, out_dir):
    normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    generator = torch.Generator(device=pipe.device).manual_seed(SEED)
    capture = CaptureStep(pipe.scheduler, pipe.vae, out_dir)
    pipe.scheduler.step = capture

    with torch.cuda.amp.autocast(), torch.inference_mode():
        prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = pipe.encode_prompt(
            ["model is wearing a " + caption], num_images_per_prompt=1, do_classifier_free_guidance=True,
            negative_prompt=[NEGATIVE_PROMPT])
        cloth_prompt_embeds, _, _, _ = pipe.encode_prompt(
            ["a photo of " + caption], num_images_per_prompt=1, do_classifier_free_guidance=False,
            negative_prompt=[NEGATIVE_PROMPT])
        images = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            num_inference_steps=STEPS,
            generator=generator,
            eta=ETA,
            strength=1.0,
            pose_img=normalize(densepose).unsqueeze(0),
            text_embeds_cloth=cloth_prompt_embeds,
            cloth=normalize(cloth).unsqueeze(0).to(pipe.device),
            mask_image=transforms.ToTensor()(mask)[:1].unsqueeze(0),
            image=((normalize(person) + 1.0) / 2.0).unsqueeze(0),
            height=HEIGHT,
            width=WIDTH,
            guidance_scale=GUIDANCE,
            ip_adapter_image=CLIPImageProcessor()(images=cloth, return_tensors="pt").pixel_values,
        )[0]
    capture.progress.close()

    # final.png is decoded like the frames, final_pipeline.png is the pipeline's own output as a check
    with torch.autocast("cuda", enabled=False):
        to_pil(decode(pipe.vae, capture.latents, torch.float32))[0].save(out_dir / "final.png")
    images[0].save(out_dir / "final_pipeline.png")
    return capture.timesteps


if __name__ == "__main__":
    args = parse_args()
    paths = {"person": DATA / "image" / f"{args.person}.jpg",
             "cloth": DATA / "cloth" / f"{args.cloth}.jpg",
             "mask": DATA / "agnostic-mask" / f"{args.person}_mask.png",
             "densepose": DATA / "image-densepose" / f"{args.person}.jpg"}
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    person = Image.open(paths["person"]).convert("RGB").resize((WIDTH, HEIGHT))
    cloth = Image.open(paths["cloth"]).convert("RGB")
    mask = Image.open(paths["mask"]).convert("L").resize((WIDTH, HEIGHT))
    densepose = Image.open(paths["densepose"]).convert("RGB").resize((WIDTH, HEIGHT))
    caption = garment_caption(paths["cloth"].name)

    out_dir = make_run_dir("idm", args.name)
    mask.save(out_dir / "mask.png")
    timesteps = run(build_pipeline(), person, cloth, mask, densepose, caption, out_dir)
    save_config(out_dir, model="IDM-VTON", guidance_scale=GUIDANCE, height=HEIGHT, width=WIDTH,
                caption="model is wearing a " + caption,
                inputs={k: str(v) for k, v in paths.items()}, timesteps=timesteps)
