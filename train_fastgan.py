"""
Modèle 2 : FastGAN non-conditionnel (128 ou 256 px), pensé pour quelques centaines d'images.

    python train_fastgan.py --data data/pepe_clean --res 256
    python train_fastgan.py --data data/pepe_clean --resume runs/fastgan/last.pt

Recette du papier : hinge avec marges aléatoires, Adam(0.5, 0.999) lr 2e-4 pour G et D,
DiffAugment color+translation, EMA de G, batch 8–16. Les premiers Pepe apparaissent vers 5–10k
itérations, la qualité se stabilise vers 30–50k.
"""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pepegan.data import ImageBank
from pepegan.diffaug import diff_augment
from pepegan.fastgan import FastDiscriminator, FastGenerator, recon_loss
from pepegan.models import ema_update
from pepegan.utils import pick_device, save_grid


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/fastgan")
    p.add_argument("--res", type=int, default=256, choices=[128, 256])
    p.add_argument("--z_dim", type=int, default=256)
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--ndf", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--diffaug", default="color,translation")
    p.add_argument("--sample_every", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--resume", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    dev = pick_device()
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    ds = ImageBank(a.data, a.res)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                                         num_workers=a.workers, pin_memory=dev == "cuda")

    def batches():
        while True:
            yield from loader
    it = batches()

    G = FastGenerator(a.z_dim, a.ngf, a.res).to(dev)
    D = FastDiscriminator(a.ndf, a.res).to(dev)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    optG = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), a.lr, betas=(0.5, 0.999))
    print(f"G: {sum(p.numel() for p in G.parameters())/1e6:.1f}M | D: {sum(p.numel() for p in D.parameters())/1e6:.1f}M")

    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); G_ema.load_state_dict(ck["G_ema"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"]); step = ck["step"]
        print(f"reprise à l'étape {step}")

    fixed_z = torch.randn(64, a.z_dim, device=dev)
    log = open(out / "log.csv", "a", newline="")
    logw = csv.writer(log)
    t0 = time.time()

    while step < a.steps:
        real, _ = next(it)
        real = diff_augment(real.to(dev, non_blocking=True), a.diffaug)
        fake = G(torch.randn(a.batch, a.z_dim, device=dev))
        fake_aug = diff_augment(fake, a.diffaug)

        # ---------------- D : hinge (marges aléatoires 0.8–1.0) + reconstruction ----------------
        d_real, rec_all, rec_part, part = D(real, real=True)
        d_fake = D(fake_aug.detach())
        loss_rec = recon_loss(real, rec_all, rec_part, part)
        loss_d = (F.relu(torch.rand_like(d_real) * 0.2 + 0.8 - d_real).mean()
                  + F.relu(torch.rand_like(d_fake) * 0.2 + 0.8 + d_fake).mean()
                  + loss_rec)
        optD.zero_grad(set_to_none=True)
        loss_d.backward()
        optD.step()

        # ---------------- G ----------------
        loss_g = -D(fake_aug).mean()
        optG.zero_grad(set_to_none=True)
        loss_g.backward()
        optG.step()

        step += 1
        ema_update(G_ema, G, min(a.ema, (1 + step) / (10 + step)))

        if step % 100 == 0:
            it_s = 100 / (time.time() - t0); t0 = time.time()
            gap = (d_real.mean() - d_fake.mean()).item()
            print(f"[{step:6d}] D {loss_d.item():.3f} (rec {loss_rec.item():.3f}) | G {loss_g.item():.3f} | "
                  f"D(x) {d_real.mean().item():+.2f} D(G(z)) {d_fake.mean().item():+.2f} écart {gap:+.2f} | "
                  f"{it_s:.1f} it/s")
            logw.writerow([step, loss_d.item(), loss_rec.item(), loss_g.item(),
                           d_real.mean().item(), d_fake.mean().item()])
            log.flush()

        if step % a.sample_every == 0:
            with torch.no_grad():
                save_grid(torch.cat([G_ema(z) for z in fixed_z.split(16)]), out / "samples" / f"{step:07d}.png")

        if step % a.ckpt_every == 0 or step == a.steps:
            cfg = dict(arch="fastgan", z_dim=a.z_dim, ngf=a.ngf, res=a.res)
            ck = dict(G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(),
                      optG=optG.state_dict(), optD=optD.state_dict(), step=step, cfg=cfg)
            torch.save(ck, out / "last.pt")
            if step % (a.ckpt_every * 4) == 0:
                torch.save(ck, out / f"ckpt_{step:07d}.pt")
    log.close()


if __name__ == "__main__":
    main()
