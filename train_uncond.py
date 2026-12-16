"""
Phase 1 : GAN non-conditionnel  z ~ N(0, I)  ->  image de Pepe.

    python train_uncond.py --data data/pepe_clean --res 64

Recette (hyperparamètres par défaut) :
  - perte hinge, SpectralNorm G+D, self-attention 32x32       (SAGAN)
  - TTUR : lr_D = 4e-4 > lr_G = 1e-4, Adam(beta1=0, beta2=0.9) (SAGAN / BigGAN)
  - DiffAugment color+translation+cutout                       (petit dataset)
  - EMA des poids de G (decay 0.999) pour les échantillons     (BigGAN/StyleGAN)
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
from pepegan.models import Discriminator, Generator, ema_update
from pepegan.utils import pick_device, recalibrate_bn, save_grid


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dossier d'images (récursif)")
    p.add_argument("--out", default="runs/uncond")
    p.add_argument("--res", type=int, default=64, choices=[32, 64, 128, 256])
    p.add_argument("--ch", type=int, default=32, help="largeur de base (32 pour ~600 images, 64 au-delà de ~5k)")
    p.add_argument("--z_dim", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=30000, help="itérations de G")
    p.add_argument("--n_dis", type=int, default=1, help="pas de D par pas de G")
    p.add_argument("--lr_g", type=float, default=1e-4)
    p.add_argument("--lr_d", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--diffaug", default="color,translation,cutout")
    p.add_argument("--sample_every", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--resume", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def infinite(loader):
    while True:
        yield from loader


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
    batches = infinite(loader)

    G = Generator(a.z_dim, a.ch, a.res).to(dev)
    D = Discriminator(a.ch, a.res).to(dev)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    optG = torch.optim.Adam(G.parameters(), a.lr_g, betas=(a.beta1, a.beta2))
    optD = torch.optim.Adam(D.parameters(), a.lr_d, betas=(a.beta1, a.beta2))
    print(f"G: {sum(p.numel() for p in G.parameters())/1e6:.1f}M params | "
          f"D: {sum(p.numel() for p in D.parameters())/1e6:.1f}M params")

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
        # ---------------- D ----------------
        for _ in range(a.n_dis):
            real, _ = next(batches)
            real = real.to(dev, non_blocking=True)
            with torch.no_grad():
                fake = G(torch.randn(a.batch, a.z_dim, device=dev))
            d_real = D(diff_augment(real, a.diffaug))
            feat_std = D.last_features.std(0).mean().item()  # ~0 => D ignore son entrée
            d_fake = D(diff_augment(fake, a.diffaug))
            loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
            optD.zero_grad(set_to_none=True)
            loss_d.backward()
            optD.step()

        # ---------------- G ----------------
        fake = G(torch.randn(a.batch, a.z_dim, device=dev))
        loss_g = -D(diff_augment(fake, a.diffaug)).mean()
        optG.zero_grad(set_to_none=True)
        loss_g.backward()
        optG.step()

        step += 1
        ema_update(G_ema, G, min(a.ema, (1 + step) / (10 + step)))

        if step % 100 == 0:
            it_s = 100 / (time.time() - t0); t0 = time.time()
            gap = (d_real.mean() - d_fake.mean()).item()
            print(f"[{step:6d}] D {loss_d.item():.3f} | G {loss_g.item():.3f} | "
                  f"D(x) {d_real.mean().item():+.2f} D(G(z)) {d_fake.mean().item():+.2f} | "
                  f"écart {gap:+.3f} std(D(x)) {d_real.std().item():.3f} feat {feat_std:.3g} | {it_s:.1f} it/s")
            if step >= 500 and abs(gap) < 0.02 and d_real.std().item() < 0.02:
                print("  /!\\ D sort la même valeur pour toutes les images (D mort) : "
                      "arrête et baisse --lr_d, ou réduis --ch")
            logw.writerow([step, loss_d.item(), loss_g.item(), d_real.mean().item(), d_fake.mean().item(),
                           gap, d_real.std().item(), feat_std])
            log.flush()

        if step % a.sample_every == 0:
            Gs = recalibrate_bn(G_ema, n_batches=8, batch=a.batch, device=dev)
            with torch.no_grad():
                save_grid(Gs(fixed_z), out / "samples" / f"{step:07d}.png")

        if step % a.ckpt_every == 0 or step == a.steps:
            Gs = recalibrate_bn(G_ema, device=dev)
            cfg = dict(z_dim=a.z_dim, ch=a.ch, res=a.res)
            ck = dict(G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(), G_infer=Gs.state_dict(),
                      optG=optG.state_dict(), optD=optD.state_dict(), step=step, cfg=cfg)
            torch.save(ck, out / "last.pt")
            if step % (a.ckpt_every * 4) == 0:
                torch.save(ck, out / f"ckpt_{step:07d}.pt")
    log.close()


if __name__ == "__main__":
    main()
