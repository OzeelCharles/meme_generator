"""
Génération à partir d'un vecteur bruit (et optionnellement d'un prompt).

    python generate.py --ckpt runs/uncond/last.pt --n 64
    python generate.py --ckpt runs/text/last.pt --prompt "sad pepe the frog crying" --n 16
    python generate.py --ckpt runs/uncond/last.pt --interp 10      # interpolation entre 2 bruits
    python generate.py --ckpt runs/fastgan/last.pt --n 16           # checkpoint FastGAN (détecté tout seul)
"""
import argparse

import torch

from pepegan.models import Generator
from pepegan.utils import save_grid, truncated_noise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", default=None)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--trunc", type=float, default=100.0, help="ex. 0.7 : plus propre, moins varié")
    p.add_argument("--interp", type=int, default=0, help="nombre d'étapes d'interpolation z1 -> z2")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="out.png")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.seed is not None:
        torch.manual_seed(a.seed)
    ck = torch.load(a.ckpt, map_location=dev)
    cfg = ck["cfg"]
    if cfg.get("arch") == "fastgan":
        from pepegan.fastgan import FastGenerator
        G = FastGenerator(cfg["z_dim"], cfg["ngf"], cfg["res"]).to(dev)
        G.load_state_dict(ck["G_ema"])
    else:
        G = Generator(cfg["z_dim"], cfg["ch"], cfg["res"], text_dim=cfg.get("text_dim", 0)).to(dev)
        G.load_state_dict(ck.get("G_infer", ck["G_ema"]))
    G.eval()

    if a.interp:
        z1, z2 = truncated_noise(2, cfg["z_dim"], a.trunc, dev)
        t = torch.linspace(0, 1, a.interp, device=dev)[:, None]
        z = (1 - t) * z1 + t * z2
    else:
        z = truncated_noise(a.n, cfg["z_dim"], a.trunc, dev)

    e = None
    if a.prompt:
        if not cfg.get("text_dim"):
            raise SystemExit("Ce checkpoint n'est pas conditionné par le texte (phase 1).")
        from pepegan.text_encoder import TextEncoder
        e = TextEncoder(dev).encode_text([a.prompt]).to(dev).expand(z.size(0), -1)

    with torch.no_grad():
        x = G(z, e)
    save_grid(x, a.out, nrow=a.interp or None)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
