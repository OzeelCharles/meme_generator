"""
Architecture GAN pour Pepe (SNGAN/BigGAN-lite + Self-Attention + projection).

Choix (petit dataset de quelques milliers d'images, GPU 8 Go) :
  * Générateur ResNet avec upsampling nearest + conv 3x3 (pas de ConvTranspose -> pas d'artefacts damier).
  * Spectral Norm dans G et D (SAGAN) : stabilise fortement l'entraînement.
  * Self-attention à 32x32 : aide la cohérence globale (yeux/bouche/contour du visage).
  * Conditionnement prévu dès le départ mais INACTIF en phase 1 :
      - G : BatchNorm conditionnelle (FiLM) initialisée à zéro -> identité quand on ajoute le texte.
      - D : discriminateur à projection (Miyato & Koyama 2018) sur l'embedding texte.
    Le fine-tuning texte charge donc les poids non-conditionnels sans rien casser.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN


def _sn_conv(cin, cout, k=3, p=1):
    return SN(nn.Conv2d(cin, cout, k, padding=p))


class CondBatchNorm(nn.Module):
    """BatchNorm + modulation FiLM par un vecteur de condition. Init à zéro = BN normale."""

    def __init__(self, ch, cond_dim=0):
        super().__init__()
        self.bn = nn.BatchNorm2d(ch)
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.gamma = nn.Linear(cond_dim, ch)
            self.beta = nn.Linear(cond_dim, ch)
            for l in (self.gamma, self.beta):
                nn.init.zeros_(l.weight)
                nn.init.zeros_(l.bias)

    def forward(self, x, c=None):
        h = self.bn(x)
        if self.cond_dim > 0 and c is not None:
            h = h * (1 + self.gamma(c)[:, :, None, None]) + self.beta(c)[:, :, None, None]
        return h


class SelfAttention(nn.Module):
    """Self-attention SAGAN, gamma initialisé à 0 (le bloc s'active progressivement)."""

    def __init__(self, ch):
        super().__init__()
        self.q = SN(nn.Conv2d(ch, ch // 8, 1))
        self.k = SN(nn.Conv2d(ch, ch // 8, 1))
        self.v = SN(nn.Conv2d(ch, ch // 2, 1))
        self.o = SN(nn.Conv2d(ch // 2, ch, 1))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)                  # B, HW, C/8
        k = F.max_pool2d(self.k(x), 2).flatten(2)                 # B, C/8, HW/4
        v = F.max_pool2d(self.v(x), 2).flatten(2)                 # B, C/2, HW/4
        attn = torch.softmax(q @ k, dim=-1)                       # B, HW, HW/4
        out = (v @ attn.transpose(1, 2)).view(b, c // 2, h, w)
        return x + self.gamma * self.o(out)


class GBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.bn1 = CondBatchNorm(cin, cond_dim)
        self.conv1 = _sn_conv(cin, cout)
        self.bn2 = CondBatchNorm(cout, cond_dim)
        self.conv2 = _sn_conv(cout, cout)
        self.skip = SN(nn.Conv2d(cin, cout, 1))

    def forward(self, x, c=None):
        h = F.relu(self.bn1(x, c))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h, c)))
        return h + self.skip(F.interpolate(x, scale_factor=2, mode="nearest"))


# LeakyReLU dans D : avec ReLU, les features finales peuvent toutes tomber à 0 ("D mort") ;
# D sort alors la même valeur pour toute image et G ne reçoit plus aucun signal.
D_SLOPE = 0.2


class DBlock(nn.Module):
    def __init__(self, cin, cout, down=True, first=False):
        super().__init__()
        self.first, self.down = first, down
        self.conv1 = _sn_conv(cin, cout)
        self.conv2 = _sn_conv(cout, cout)
        self.skip = SN(nn.Conv2d(cin, cout, 1)) if (cin != cout or down) else None

    def forward(self, x):
        h = x if self.first else F.leaky_relu(x, D_SLOPE)
        h = self.conv2(F.leaky_relu(self.conv1(h), D_SLOPE))
        if self.down:
            h = F.avg_pool2d(h, 2)
        s = x
        if self.skip is not None:
            s = self.skip(s)
            if self.down:
                s = F.avg_pool2d(s, 2)
        return h + s


def _channels(res, ch):
    # nombre de blocs = log2(res) - 2  (4x4 -> res)
    n = int(math.log2(res)) - 2
    mults = {3: [8, 4, 2], 4: [8, 8, 4, 2], 5: [8, 8, 4, 2, 1], 6: [8, 8, 8, 4, 2, 1]}[n]
    return [ch * m for m in mults]


class Generator(nn.Module):
    def __init__(self, z_dim=128, ch=64, res=64, text_dim=0, cond_dim=128):
        super().__init__()
        self.z_dim, self.res, self.text_dim = z_dim, res, text_dim
        chans = _channels(res, ch)
        self.cond_dim = cond_dim if text_dim > 0 else 0
        if self.cond_dim:
            # projection de l'embedding CLIP (+ bruit z) vers le vecteur de condition
            self.text_proj = nn.Sequential(nn.Linear(text_dim, cond_dim), nn.LeakyReLU(0.2),
                                           nn.Linear(cond_dim, cond_dim))
        self.fc = SN(nn.Linear(z_dim, 4 * 4 * chans[0]))
        self.blocks = nn.ModuleList()
        self.attn_at = None
        size = 4
        for i in range(len(chans) - 1):
            self.blocks.append(GBlock(chans[i], chans[i + 1], self.cond_dim))
            size *= 2
            if size == 32:
                self.attn_at = i
                self.attn = SelfAttention(chans[i + 1])
        # dernier bloc vers la résolution finale
        self.blocks.append(GBlock(chans[-1], chans[-1], self.cond_dim))
        self.out_bn = nn.BatchNorm2d(chans[-1])
        self.out_conv = _sn_conv(chans[-1], 3)
        self.c0 = chans[0]

    def forward(self, z, text_emb=None):
        c = self.text_proj(text_emb) if (self.cond_dim and text_emb is not None) else None
        h = self.fc(z).view(z.size(0), self.c0, 4, 4)
        for i, blk in enumerate(self.blocks):
            h = blk(h, c)
            if i == self.attn_at:
                h = self.attn(h)
        return torch.tanh(self.out_conv(F.relu(self.out_bn(h))))


class Discriminator(nn.Module):
    def __init__(self, ch=64, res=64, text_dim=0):
        super().__init__()
        chans = list(reversed(_channels(res, ch)))   # petit -> grand
        self.blocks = nn.ModuleList([DBlock(3, chans[0], first=True)])
        size = res // 2
        self.attn_at = None
        for i in range(len(chans) - 1):
            if size == 32:
                self.attn_at = len(self.blocks) - 1
                self.attn = SelfAttention(chans[i])
            self.blocks.append(DBlock(chans[i], chans[i + 1]))
            size //= 2
        self.blocks.append(DBlock(chans[-1], chans[-1], down=False))
        self.fc = SN(nn.Linear(chans[-1], 1))
        self.text_dim = text_dim
        if text_dim > 0:
            self.embed = SN(nn.Linear(text_dim, chans[-1]))

    def forward(self, x, text_emb=None):
        h = x
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i == self.attn_at:
                h = self.attn(h)
        h = F.leaky_relu(h, D_SLOPE).sum(dim=(2, 3))  # global sum pooling
        self.last_features = h.detach()               # pour le diagnostic dans la boucle
        out = self.fc(h).squeeze(1)
        if self.text_dim > 0 and text_emb is not None:  # terme de projection
            out = out + (self.embed(text_emb) * h).sum(1)
        return out


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)
