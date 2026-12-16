"""
Génération avec le LoRA Stable Diffusion entraîné par train_sd_lora.py.

    python generate_sd.py --lora runs/sd_lora --n 16 --out pepes_sd.png

Le prompt par défaut est celui de l'entraînement (runs/sd_lora/prompt.txt).
"""
import argparse
from pathlib import Path

import torch

from train_sd_lora import BASE_MODEL, save_images


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lora", default="runs/sd_lora", help="dossier contenant pytorch_lora_weights.safetensors")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--prompt", default=None, help="par défaut : le prompt d'entraînement")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=7.0, help="guidance scale")
    p.add_argument("--lora_scale", type=float, default=1.0, help="force du LoRA (0 = SD de base)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out_sd.png")
    a = p.parse_args()

    from diffusers import StableDiffusionPipeline

    prompt = a.prompt or (Path(a.lora) / "prompt.txt").read_text(encoding="utf-8").strip()
    pipe = StableDiffusionPipeline.from_pretrained(a.model, safety_checker=None, requires_safety_checker=False)
    pipe.to(torch.float16)
    pipe.to("cuda")
    pipe.load_lora_weights(a.lora)
    g = torch.Generator("cuda").manual_seed(a.seed)
    imgs = []
    for k in range(0, a.n, 8):
        imgs += pipe([prompt] * min(8, a.n - k), num_inference_steps=a.steps, guidance_scale=a.cfg,
                     generator=g, cross_attention_kwargs={"scale": a.lora_scale}).images
    save_images(imgs, a.out)
    print(f"{len(imgs)} images ({prompt!r}) -> {a.out}")


if __name__ == "__main__":
    main()
