"""Chargement des images (et éventuellement des légendes) en mémoire GPU-friendly."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


def load_image(path, res):
    img = Image.open(path)
    img.seek(0)  # 1re frame pour les gifs
    img = img.convert("RGBA")
    # les Pepe sont souvent des PNG transparents -> fond blanc plutôt que noir
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((res, res), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


class ImageBank(torch.utils.data.Dataset):
    """Toutes les images pré-chargées en uint8 (3k images 64x64 ~ 37 Mo)."""

    def __init__(self, root, res=64, files=None):
        paths = files if files is not None else list_images(root)
        arrs, kept = [], []
        for p in paths:
            try:
                arrs.append(load_image(p, res))
                kept.append(p)
            except Exception as e:  # image corrompue
                print(f"[skip] {p}: {e}")
        if not arrs:
            raise RuntimeError(f"Aucune image trouvée dans {root}")
        self.paths = kept
        self.data = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
        print(f"{len(self.data)} images chargées en {res}x{res}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i].float() / 127.5 - 1.0
        if torch.rand(()) < 0.5:
            x = x.flip(2)
        return x, i


def read_captions(csv_path, image_root):
    """CSV avec colonnes `file,caption` (file relatif à image_root). Plusieurs lignes par image autorisées."""
    root = Path(image_root)
    pairs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = root / row["file"]
            if p.exists() and row["caption"].strip():
                pairs.append((p, row["caption"].strip()))
    return pairs
