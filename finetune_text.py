"""
Phase 2 : fine-tuning texte -> image à partir du GAN non-conditionnel.

    python finetune_text.py --data data/pepe --captions data/captions.csv --init runs/uncond/last.pt

Mécanisme :
  - prompt -> CLIP text encoder (gelé) -> e (512-d, normalisé)
  - G : e -> MLP -> vecteur c qui module chaque BatchNorm (FiLM, initialisé à zéro => au départ
        G conditionnel == G non-conditionnel, on ne perd rien de la phase 1)
  - D : discriminateur à projection  D(x, e) = f(x) + <W e, phi(x)>
  - perte "matching-aware" (GAN-INT-CLS) : (image réelle, mauvais texte) est traité comme faux,
    sinon D ignore le texte.
  - text dropout (10 %) : le modèle garde la génération sans prompt.
"""
import argparse
import copy
import csv
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pepegan.data import ImageBank, read_captions
from pepegan.diffaug import diff_augment
from pepegan.models import Discriminator, Generator, ema_update
from pepegan.text_encoder import TextEncoder
from pepegan.utils import pick_device, recalibrate_bn, save_grid


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--captions", required=True, help="CSV file,caption")
    p.add_argument("--init", required=True, help="checkpoint de la phase 1")
    p.add_argument("--out", default="runs/text")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--lr_g", type=float, default=5e-5)
    p.add_argument("--lr_d", type=float, default=2e-4)
    p.add_argument("--lr_new_mult", type=float, default=4.0, help="lr x N pour les couches texte nouvelles")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--mismatch_w", type=float, default=0.5)
    p.add_argument("--text_drop", type=float, default=0.1)
    p.add_argument("--text_noise", type=float, default=0.05, help="augmentation de l'embedding texte")
    p.add_argument("--diffaug", default="color,translation,cutout")
    p.add_argument("--prompts", nargs="*", default=None, help="prompts suivis pendant l'entraînement")
    p.add_argument("--sample_every", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def split_params(model, new_prefixes):
    new, old = [], []
    for n, p in model.named_parameters():
        (new if any(k in n for k in new_prefixes) else old).append(p)
    return old, new


def main():
    a = get_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    dev = pick_device()
    torch.backends.cudnn.benchmark = True
    out = Path(a.out); (out / "samples").mkdir(parents=True, exist_ok=True)

    init = torch.load(a.init, map_location=dev)
    cfg = init["cfg"]

    # ---- données : images + légendes encodées une fois pour toutes ----
    pairs = read_captions(a.captions, a.data)
    files = sorted({p for p, _ in pairs})
    ds = ImageBank(a.data, cfg["res"], files=files)
    idx_of = {p: i for i, p in enumerate(ds.paths)}
    pairs = [(idx_of[p], c) for p, c in pairs if p in idx_of]
    print(f"{len(pairs)} paires (image, texte) sur {len(ds)} images")
    enc = TextEncoder(dev)
    captions = [c for _, c in pairs]
    text_bank = enc.encode_text(captions)                       # N_pairs x 512
    img_idx = torch.tensor([i for i, _ in pairs])
    text_dim = text_bank.size(1)

    # ---- modèles conditionnels initialisés depuis la phase 1 ----
    G = Generator(cfg["z_dim"], cfg["ch"], cfg["res"], text_dim=text_dim).to(dev)
    D = Discriminator(cfg["ch"], cfg["res"], text_dim=text_dim).to(dev)
    mg = G.load_state_dict(init["G_ema"], strict=False)  # on part des poids EMA (meilleurs)
    md = D.load_state_dict(init["D"], strict=False)
    assert not mg.unexpected_keys and not md.unexpected_keys
    print(f"nouvelles couches G: {len(mg.missing_keys)} tenseurs | D: {len(md.missing_keys)} tenseurs")
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)

    new_keys = ("text_proj", ".gamma.", ".beta.", "embed")
    g_old, g_new = split_params(G, new_keys)
    d_old, d_new = split_params(D, new_keys)
    optG = torch.optim.Adam([{"params": g_old}, {"params": g_new, "lr": a.lr_g * a.lr_new_mult}],
                            a.lr_g, betas=(0.0, 0.9))
    optD = torch.optim.Adam([{"params": d_old}, {"params": d_new, "lr": a.lr_d * a.lr_new_mult}],
                            a.lr_d, betas=(0.0, 0.9))

    def sample_batch():
        k = torch.randint(0, len(pairs), (a.batch,))
        x = ds.data[img_idx[k]].float().div(127.5).sub(1)
        flip = torch.rand(a.batch) < 0.5
        x[flip] = x[flip].flip(3)
        return x.to(dev), text_bank[k].to(dev)

    def noisy(e):
        return F.normalize(e + a.text_noise * torch.randn_like(e), dim=-1)

    def text_sampler(n):
        return text_bank[torch.randint(0, len(text_bank), (n,))].to(dev)

    prompts = a.prompts or list(dict.fromkeys(captions))[:8]
    prompt_emb = enc.encode_text(prompts).to(dev)
    n_per = 8
    fixed_z = torch.randn(n_per, cfg["z_dim"], device=dev).repeat(len(prompts), 1)
    fixed_e = prompt_emb.repeat_interleave(n_per, 0)
    (out / "prompts.txt").write_text("\n".join(prompts), encoding="utf-8")

    log = open(out / "log.csv", "a", newline=""); logw = csv.writer(log)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        use_text = random.random() > a.text_drop
        # ---------------- D ----------------
        real, e = sample_batch()
        e_in = noisy(e) if use_text else None
        z = torch.randn(a.batch, cfg["z_dim"], device=dev)
        with torch.no_grad():
            fake = G(z, e_in)
        d_real = D(diff_augment(real, a.diffaug), e_in)
        d_fake = D(diff_augment(fake, a.diffaug), e_in)
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
        if use_text:  # vraie image + mauvais texte -> faux
            e_wrong = e_in.roll(1, 0)
            d_mis = D(diff_augment(real, a.diffaug), e_wrong)
            loss_d = loss_d + a.mismatch_w * F.relu(1 + d_mis).mean()
        optD.zero_grad(set_to_none=True); loss_d.backward(); optD.step()

        # ---------------- G ----------------
        z = torch.randn(a.batch, cfg["z_dim"], device=dev)
        fake = G(z, e_in)
        loss_g = -D(diff_augment(fake, a.diffaug), e_in).mean()
        optG.zero_grad(set_to_none=True); loss_g.backward(); optG.step()
        ema_update(G_ema, G, min(a.ema, (1 + step) / (10 + step)))

        if step % 100 == 0:
            it_s = 100 / (time.time() - t0); t0 = time.time()
            print(f"[{step:6d}] D {loss_d.item():.3f} | G {loss_g.item():.3f} | "
                  f"D(x) {d_real.mean().item():+.2f} D(G(z)) {d_fake.mean().item():+.2f} | {it_s:.1f} it/s")
            logw.writerow([step, loss_d.item(), loss_g.item()]); log.flush()

        if step % a.sample_every == 0:
            Gs = recalibrate_bn(G_ema, n_batches=8, batch=a.batch, device=dev, text_sampler=text_sampler)
            with torch.no_grad():
                save_grid(Gs(fixed_z, fixed_e), out / "samples" / f"{step:07d}.png", nrow=n_per)

        if step % a.ckpt_every == 0 or step == a.steps:
            Gs = recalibrate_bn(G_ema, device=dev, text_sampler=text_sampler)
            ck = dict(G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(), G_infer=Gs.state_dict(),
                      step=step, cfg=dict(cfg, text_dim=text_dim))
            torch.save(ck, out / "last.pt")
    log.close()


if __name__ == "__main__":
    main()
