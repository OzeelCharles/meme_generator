"""
Crée un premier jeu de paires (image, texte) par étiquetage zéro-shot avec CLIP.
Le résultat (data/captions.csv) est un point de départ : relis-le / corrige-le à la main,
la qualité du modèle texte->image dépend directement de la qualité des légendes.

    python auto_caption.py --data data/pepe --out data/captions.csv
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from pepegan.data import list_images
from pepegan.text_encoder import TextEncoder

ATTRS = {
    "emotion": ["sad", "crying", "smug", "happy", "laughing", "angry", "shocked", "thinking",
                "smiling peacefully", "neutral", "scared", "in love"],
    "style": ["cartoon drawing", "pixel art", "realistic painting", "rough sketch", "3d render"],
    "extra": ["wearing a hat", "wearing sunglasses", "wearing a suit", "drinking coffee",
              "with hands on its face", "wearing a hoodie", "holding a weapon", "in a crowd",
              "with text written on the image"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="data/captions.csv")
    p.add_argument("--extra_thresh", type=float, default=0.35)
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = TextEncoder(dev)
    paths = list_images(a.data)
    txt = {k: enc.encode_text([f"a picture of pepe the frog, {v}" for v in vs]) for k, vs in ATTRS.items()}
    scale = enc.model.logit_scale.exp().item()

    rows = []
    for i in range(0, len(paths), 64):
        chunk = paths[i:i + 64]
        imgs = [Image.open(q).convert("RGB") for q in chunk]
        im = enc.encode_images(imgs)
        probs = {k: (scale * im @ t.T).softmax(-1) for k, t in txt.items()}
        for j, q in enumerate(chunk):
            emo = ATTRS["emotion"][probs["emotion"][j].argmax()]
            sty = ATTRS["style"][probs["style"][j].argmax()]
            pe, ie = probs["extra"][j].max(0)
            cap = f"{emo} pepe the frog, {sty}"
            if pe > a.extra_thresh:
                cap += f", {ATTRS['extra'][ie]}"
            rows.append((q.relative_to(a.data).as_posix(), cap))
        print(f"{min(i + 64, len(paths))}/{len(paths)}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "caption"]); w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
