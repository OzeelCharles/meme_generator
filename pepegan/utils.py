import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def save_grid(x, path, nrow=None):
    """x : tenseur B,3,H,W dans [-1,1]."""
    x = ((x.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    b, _, h, w = x.shape
    nrow = nrow or int(math.ceil(math.sqrt(b)))
    ncol = int(math.ceil(b / nrow))
    grid = np.full((ncol * (h + 2) + 2, nrow * (w + 2) + 2, 3), 255, np.uint8)
    for i in range(b):
        r, c = divmod(i, nrow)
        grid[2 + r * (h + 2):2 + r * (h + 2) + h, 2 + c * (w + 2):2 + c * (w + 2) + w] = x[i].permute(1, 2, 0).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


def truncated_noise(n, dim, trunc=1.0, device="cpu"):
    """Truncation trick : re-tire les composantes |z|>trunc. trunc<1 = moins de diversité, plus de qualité."""
    z = torch.randn(n, dim, device=device)
    if trunc < 10:
        bad = z.abs() > trunc
        while bad.any():
            z[bad] = torch.randn(int(bad.sum()), device=device)
            bad = z.abs() > trunc
    return z


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    print("ATTENTION : CUDA indisponible, entraînement sur CPU (très lent). Voir README pour installer torch+CUDA.")
    return "cpu"


@torch.no_grad()
def recalibrate_bn(G, n_batches=16, batch=64, device="cpu", text_sampler=None):
    """'Standing statistics' (BigGAN) : recalcule les stats BatchNorm du G-EMA avant l'inférence.
    Les running stats copiées depuis G ne correspondent pas exactement aux poids EMA."""
    import copy
    G = copy.deepcopy(G)
    bns = [m for m in G.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # moyenne cumulative
    G.train()
    for _ in range(n_batches):
        z = torch.randn(batch, G.z_dim, device=device)
        t = text_sampler(batch) if text_sampler is not None else None
        G(z, t)
    return G.eval()
