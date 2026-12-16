"""
FastGAN (Liu et al., ICLR 2021, "Towards Faster and Stabilized GAN Training for High-fidelity
Few-shot Image Synthesis") — version non-conditionnelle, 128x128 ou 256x256.

Ce qui le rend adapté à ~600 images :
  * Skip-Layer Excitation (SLE) dans G : les features basse résolution modulent canal par canal
    les features haute résolution -> gradients courts, entraînement rapide et stable.
  * D auto-supervisé : en plus de dire réel/faux, D doit RECONSTRUIRE l'image réelle à partir de ses
    features 8x8 (image entière) et d'un quart de ses features 16x16 (un morceau). Il est obligé
    d'apprendre une vraie représentation des Pepe au lieu de mémoriser le dataset.
  * Réseaux légers (G ~ 25M params en 256, entraînable sur un seul GPU en quelques heures).

Simplification par rapport au papier : perte de reconstruction L1 au lieu de LPIPS
(évite une dépendance et un téléchargement), pas de branche D basse résolution séparée.
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN


def conv(*a, **k):
    return SN(nn.Conv2d(*a, **k))


def convT(*a, **k):
    return SN(nn.ConvTranspose2d(*a, **k))


class GLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * torch.sigmoid(b)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class NoiseInjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, _, h, w = x.shape
        return x + self.weight * torch.randn(b, 1, h, w, device=x.device, dtype=x.dtype)


class SLE(nn.Module):
    """Skip-Layer Excitation : feat_small (4x4 / 8x8 / 16x16) -> poids par canal pour feat_big."""

    def __init__(self, ch_small, ch_big):
        super().__init__()
        self.main = nn.Sequential(nn.AdaptiveAvgPool2d(4), conv(ch_small, ch_big, 4, 1, 0, bias=False), Swish(),
                                  conv(ch_big, ch_big, 1, 1, 0, bias=False), nn.Sigmoid())

    def forward(self, feat_small, feat_big):
        return feat_big * self.main(feat_small)


def up_block(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         conv(cin, cout * 2, 3, 1, 1, bias=False), nn.BatchNorm2d(cout * 2), GLU())


def up_block_comp(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         conv(cin, cout * 2, 3, 1, 1, bias=False), NoiseInjection(), nn.BatchNorm2d(cout * 2), GLU(),
                         conv(cout, cout * 2, 3, 1, 1, bias=False), NoiseInjection(), nn.BatchNorm2d(cout * 2), GLU())


def _nfc(base):
    mult = {4: 16, 8: 8, 16: 4, 32: 2, 64: 2, 128: 1, 256: 0.5}
    return {k: int(v * base) for k, v in mult.items()}


class FastGenerator(nn.Module):
    def __init__(self, z_dim=256, ngf=64, res=256):
        super().__init__()
        assert res in (128, 256), "FastGAN : --res 128 ou 256"
        self.z_dim, self.res = z_dim, res
        c = _nfc(ngf)
        self.init = nn.Sequential(convT(z_dim, c[4] * 2, 4, 1, 0, bias=False), nn.BatchNorm2d(c[4] * 2), GLU())
        self.up8 = up_block_comp(c[4], c[8])
        self.up16 = up_block(c[8], c[16])
        self.up32 = up_block_comp(c[16], c[32])
        self.up64 = up_block(c[32], c[64])
        self.up128 = up_block_comp(c[64], c[128])
        self.se64 = SLE(c[4], c[64])
        self.se128 = SLE(c[8], c[128])
        if res == 256:
            self.up256 = up_block(c[128], c[256])
            self.se256 = SLE(c[16], c[256])
        self.to_rgb = conv(c[res], 3, 3, 1, 1, bias=False)

    def forward(self, z, text_emb=None):  # text_emb ignoré : même signature que Generator
        f4 = self.init(z.view(z.size(0), -1, 1, 1))
        f8 = self.up8(f4)
        f16 = self.up16(f8)
        f32 = self.up32(f16)
        f64 = self.se64(f4, self.up64(f32))
        f = self.se128(f8, self.up128(f64))
        if self.res == 256:
            f = self.se256(f16, self.up256(f))
        return torch.tanh(self.to_rgb(f))


class DownBlockComp(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.main = nn.Sequential(conv(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2),
                                  conv(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))
        self.direct = nn.Sequential(nn.AvgPool2d(2), conv(cin, cout, 1, 1, 0, bias=False),
                                    nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))

    def forward(self, x):
        return (self.main(x) + self.direct(x)) / 2


class SimpleDecoder(nn.Module):
    """features 8x8 -> image 128x128 (pour la perte de reconstruction de D)."""

    def __init__(self, cin, nfc_base=32):
        super().__init__()
        c = _nfc(nfc_base)
        self.main = nn.Sequential(nn.AdaptiveAvgPool2d(8),
                                  up_block(cin, c[16]), up_block(c[16], c[32]),
                                  up_block(c[32], c[64]), up_block(c[64], c[128]),
                                  conv(c[128], 3, 3, 1, 1, bias=False), nn.Tanh())

    def forward(self, x):
        return self.main(x)


class FastDiscriminator(nn.Module):
    def __init__(self, ndf=64, res=256):
        super().__init__()
        assert res in (128, 256)
        self.res = res
        c = _nfc(ndf)
        if res == 256:   # 256 -> 128
            self.from_rgb = nn.Sequential(conv(3, c[256], 4, 2, 1, bias=False), nn.LeakyReLU(0.2))
            c128 = c[256]
        else:            # 128 reste 128
            self.from_rgb = nn.Sequential(conv(3, c[128], 3, 1, 1, bias=False), nn.LeakyReLU(0.2))
            c128 = c[128]
        self.down64 = DownBlockComp(c128, c[64])
        self.down32 = DownBlockComp(c[64], c[32])
        self.down16 = DownBlockComp(c[32], c[16])
        self.down8 = DownBlockComp(c[16], c[8])
        self.se16 = SLE(c128, c[16])
        self.se8 = SLE(c[64], c[8])
        self.logits = nn.Sequential(conv(c[8], c[4], 1, 1, 0, bias=False), nn.BatchNorm2d(c[4]),
                                    nn.LeakyReLU(0.2), conv(c[4], 1, 4, 1, 0, bias=False))
        self.dec_all = SimpleDecoder(c[8])
        self.dec_part = SimpleDecoder(c[16])

    def forward(self, x, real=False):
        f128 = self.from_rgb(x)
        f64 = self.down64(f128)
        f32 = self.down32(f64)
        f16 = self.se16(f128, self.down16(f32))
        f8 = self.se8(f64, self.down8(f16))
        out = self.logits(f8).flatten(1).mean(1)
        if not real:
            return out
        # reconstruction : image entière depuis 8x8, un quart choisi au hasard depuis 16x16
        part = random.randint(0, 3)
        i, j = divmod(part, 2)
        rec_all = self.dec_all(f8)
        rec_part = self.dec_part(f16[:, :, i * 8:(i + 1) * 8, j * 8:(j + 1) * 8])
        return out, rec_all, rec_part, part


def recon_loss(x, rec_all, rec_part, part):
    """L1 entre les reconstructions de D et l'image réelle (augmentée) qu'il a vue."""
    h = x.size(2) // 2
    i, j = divmod(part, 2)
    tgt_all = F.interpolate(x, size=rec_all.shape[2:], mode="area")
    tgt_part = F.interpolate(x[:, :, i * h:(i + 1) * h, j * h:(j + 1) * h], size=rec_part.shape[2:], mode="area")
    return F.l1_loss(rec_all, tgt_all) + F.l1_loss(rec_part, tgt_part)
