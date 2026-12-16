"""
Modèle 3 : fine-tuning LoRA de Stable Diffusion 1.5 sur les Pepe (512 px).

Pas de conditionnement texte pour l'instant : TOUTES les images sont associées au même prompt fixe
(--prompt). Le modèle apprend « ce prompt = un Pepe du dataset » ; à la génération on réutilise ce
prompt et seul le bruit initial varie, comme pour un GAN non-conditionnel.
Seuls de petits adaptateurs LoRA (quelques Mo) sont entraînés ; le reste de SD est gelé.

    pip install diffusers peft transformers safetensors
    python train_sd_lora.py --data data/pepe_clean
    python generate_sd.py --lora runs/sd_lora --n 16

GPU : ~10–12 Go en bf16 avec gradient checkpointing (batch 4, 512 px). Durée : 2–4k pas suffisent.
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pepegan.data import list_images, load_image

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_PROMPT = "pepe the frog, cartoon meme drawing"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/sd_lora")
    p.add_argument("--model", default=BASE_MODEL, help="modèle de base Hugging Face (SD 1.x)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt fixe associé à toutes les images")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--rank", type=int, default=16, help="rang LoRA (capacité de l'adaptateur)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--sample_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class PepeImages(torch.utils.data.Dataset):
    """Chargement paresseux (604 images en 512 px = ~475 Mo, inutile de tout garder en RAM)."""

    def __init__(self, root, res):
        self.paths, self.res = list_images(root), res
        if not self.paths:
            raise RuntimeError(f"Aucune image dans {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(load_image(self.paths[i], self.res)).permute(2, 0, 1).float() / 127.5 - 1.0
        return x.flip(2) if random.random() < 0.5 else x


def save_images(images, path):
    n = len(images)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h), "white")
    for k, im in enumerate(images):
        grid.paste(im, ((k % cols) * w, (k // cols) * h))
    grid.save(path)


def main():
    a = get_args()
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    wdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.precision]
    out = Path(a.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    tokenizer = CLIPTokenizer.from_pretrained(a.model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(a.model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(a.model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(a.model, subfolder="unet")
    sched = DDPMScheduler.from_pretrained(a.model, subfolder="scheduler")

    for m in (text_encoder, vae, unet):
        m.requires_grad_(False)
    text_encoder.to(dev, dtype=wdtype)
    vae.to(dev, dtype=wdtype)
    unet.to(dev)  # reste en fp32 : les poids LoRA entraînés doivent être en fp32 (autocast pour le calcul)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    print(f"LoRA : {sum(p.numel() for p in params)/1e6:.2f}M paramètres entraînés")

    # prompt fixe -> embedding calculé une seule fois
    with torch.no_grad():
        ids = tokenizer([a.prompt], padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(dev)
        cond = text_encoder(ids)[0].float()

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    loader = torch.utils.data.DataLoader(PepeImages(a.data, a.res), batch_size=a.batch, shuffle=True,
                                         drop_last=True, num_workers=a.workers, pin_memory=True)

    pipe = StableDiffusionPipeline.from_pretrained(a.model, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                                                   unet=unet, safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)

    def sample(tag):
        unet.eval()
        g = torch.Generator(dev).manual_seed(1234)  # même graine -> on voit l'évolution
        with torch.no_grad(), torch.autocast("cuda", dtype=wdtype, enabled=wdtype != torch.float32):
            imgs = pipe([a.prompt] * 8, num_inference_steps=30, guidance_scale=7.0, generator=g).images
        save_images(imgs, out / "samples" / f"{tag}.png")
        unet.train()

    def save(tag=None):
        lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        target = out if tag is None else out / tag
        StableDiffusionPipeline.save_lora_weights(save_directory=str(target), unet_lora_layers=lora,
                                                  safe_serialization=True)
        (target / "prompt.txt").write_text(a.prompt, encoding="utf-8")

    sample("0000000_avant")  # référence : SD de base, sans LoRA entraîné
    step, t0 = 0, time.time()
    unet.train()
    while step < a.steps:
        for x in loader:
            x = x.to(dev, dtype=wdtype, non_blocking=True)
            with torch.no_grad():
                lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
            lat = lat.float()
            noise = torch.randn_like(lat)
            t = torch.randint(0, sched.config.num_train_timesteps, (lat.size(0),), device=dev)
            noisy = sched.add_noise(lat, noise, t)
            target = noise if sched.config.prediction_type == "epsilon" else sched.get_velocity(lat, noise, t)
            with torch.autocast("cuda", dtype=wdtype, enabled=wdtype != torch.float32):
                pred = unet(noisy, t, encoder_hidden_states=cond.expand(lat.size(0), -1, -1)).sample
            loss = F.mse_loss(pred.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); lr_sched.step()
            step += 1

            if step % 50 == 0:
                print(f"[{step:5d}] loss {loss.item():.4f} | lr {lr_sched.get_last_lr()[0]:.2e} | "
                      f"{50 / (time.time() - t0):.2f} it/s")
                t0 = time.time()
            if step % a.sample_every == 0:
                sample(f"{step:07d}")
            if step % a.save_every == 0:
                save(f"step_{step:07d}")
            if step >= a.steps:
                break
    save()
    sample(f"{step:07d}_final")
    print(f"LoRA sauvegardé dans {out}")


if __name__ == "__main__":
    main()
