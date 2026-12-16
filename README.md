# Pepe GAN — from scratch

Génération de Pepe the Frog depuis un vecteur bruit `z ~ N(0, I)`, puis fine-tuning texte → image.

```
phase 1 :  z (128) ─────────────────────────► G ─► image 64x64 ─► D ─► réel/faux
phase 2 :  z (128) + CLIP("sad pepe crying") ─► G ─► image ─► D(image, texte) ─► réel & cohérent ?
```

## 1. Installation

PyTorch est actuellement installé **en version CPU**. Ta RTX 5060 (Blackwell) demande CUDA ≥ 12.8 :

```powershell
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers kagglehub
python -c "import torch; print(torch.cuda.is_available())"   # doit afficher True
```

## 2. Données

```powershell
python download_data.py <owner>/<dataset-pepe>      # -> data/pepe/
```
(Clé API dans `%USERPROFILE%\.kaggle\kaggle.json`.) N'importe quel dossier d'images marche aussi : `--data chemin`.
Les PNG transparents sont posés sur fond blanc, les images sont recadrées au centre (carré).

**Conseil qualité n°1** : nettoie le dataset. Retire les memes avec beaucoup de texte, les collages, les
images où Pepe est minuscule. Un GAN apprend mieux 2 000 images homogènes que 10 000 hétérogènes.

## 3. Trois modèles (non-conditionnels) pour `data/pepe_clean` (604 images)

| | A. GAN from scratch | B. FastGAN | C. LoRA Stable Diffusion |
|---|---|---|---|
| Script | `train_uncond.py` | `train_fastgan.py` | `train_sd_lora.py` |
| Résolution | 64 px | 128 / 256 px | 512 px |
| Taille | G 2.2M / D 3.6M (`--ch 32`) | G ~25M / D ~20M (256 px) | ~3M params LoRA (SD 860M gelé) |
| GPU / durée indicative | 4 Go, ~30k it. | 8 Go, 30–50k it. | 12 Go, 2–4k pas |
| Pré-entraîné ? | non | non | oui (SD 1.5) |
| Qualité attendue | Pepe flous mais reconnaissables | nets, quelques artefacts | la meilleure |

```bash
# A — petit GAN maison (défauts : --ch 32, 30k itérations)
python train_uncond.py --data data/pepe_clean --out runs/uncond_v2
python generate.py --ckpt runs/uncond_v2/last.pt --n 64 --trunc 0.8

# B — FastGAN (SLE + D auto-supervisé qui reconstruit l'image)
python train_fastgan.py --data data/pepe_clean --res 256
python generate.py --ckpt runs/fastgan/last.pt --n 16

# C — LoRA Stable Diffusion, prompt fixe = pas de conditionnement texte
pip install diffusers peft safetensors
python train_sd_lora.py --data data/pepe_clean
python generate_sd.py --lora runs/sd_lora --n 16
```

**Conseil** : lance d'abord chaque script avec `--steps 200` pour vérifier qu'il tourne sur le cluster.
Pour C, `samples/0000000_avant.png` montre SD *sans* LoRA : compare avec les échantillons suivants.
`data/` est dans le `.gitignore` : copie `data/pepe_clean` à la main sur le cluster.

## 3 bis. Détails du modèle A — GAN non-conditionnel

```powershell
python train_uncond.py --data data/pepe_clean --res 64      # ~60k itérations (dataset nettoyé, 604 images)
python train_uncond.py --data data/pepe_clean --resume runs/uncond/last.pt   # reprise
```
Suivi : `runs/uncond/samples/*.png` (même `z` fixe à chaque fois → on voit l'évolution), `runs/uncond/log.csv`.

Génération :
```powershell
python generate.py --ckpt runs/uncond/last.pt --n 64 --trunc 0.8 --out pepes.png
python generate.py --ckpt runs/uncond/last.pt --interp 10 --out interp.png
```

## 4. Phase 2 — fine-tuning texte → image

```powershell
python auto_caption.py --data data/pepe --out data/captions.csv   # légendes de départ (CLIP zéro-shot)
# -> relis / corrige data/captions.csv à la main (colonnes file,caption ; plusieurs lignes par image OK)
python finetune_text.py --data data/pepe --captions data/captions.csv --init runs/uncond/last.pt `
    --prompts "sad pepe the frog crying" "smug pepe the frog" "angry pepe the frog"
python generate.py --ckpt runs/text/last.pt --prompt "smug pepe the frog wearing sunglasses" --n 16
```

## Architecture et hyperparamètres retenus (et pourquoi)

| Élément | Choix | Pourquoi |
|---|---|---|
| Base | ResNet G/D type SNGAN/BigGAN-lite | bien plus stable qu'un DCGAN pur |
| Upsampling | nearest + conv 3×3 | pas d'artefacts en damier (ConvTranspose) |
| Normalisation | Spectral Norm dans G **et** D ; BatchNorm dans G | SAGAN : stabilité, D Lipschitz |
| Activation D | LeakyReLU 0.2 | avec ReLU, D peut « mourir » (même sortie pour toute image) |
| Attention | Self-attention à 32×32 dans G et D | cohérence globale (2 yeux, bouche, contour) |
| Perte | hinge | standard SAGAN/BigGAN, plus stable que BCE |
| Optimiseur | Adam β=(0, 0.9), **lr_G = 1e-4, lr_D = 2e-4** (TTUR), 1 pas D / pas G | TTUR remplace n_critic=5 |
| Petit dataset | **DiffAugment** color + translation + cutout sur réel ET faux | la cause n°1 d'échec avec < 10k images = D qui sur-apprend |
| Échantillons | EMA de G (0.999) + recalcul des stats BN | images nettement plus propres |
| Bruit | z ∈ ℝ¹²⁸, truncation trick à l'inférence | compromis qualité/diversité réglable |
| Batch | 64 | |
| Taille | 64×64, `--ch 32` par défaut (G 2.2M, D 3.6M) ; `--ch 64` (8.8M/14.5M) pour > 5k images | un D trop gros mémorise 600 images |
| Texte | CLIP ViT-B/32 gelé → FiLM dans les BN de G (init 0) + D à projection | ajoute le texte sans casser la phase 1 |
| Perte texte | matching-aware (réel + mauvais texte = faux, poids 0.5), text-dropout 10 %, bruit sur l'embedding | sinon D ignore le texte ; garde le mode sans prompt |

### Diagnostic pendant l'entraînement
- `D(x)` ≈ +1 et `D(G(z))` ≈ −1 dès le début et ne bouge plus, échantillons figés → **D gagne** :
  augmente DiffAugment, baisse `--lr_d`, ou ajoute des données.
- Tous les échantillons identiques → **mode collapse** : reviens au checkpoint précédent, baisse `--lr_g`.
- Perte D bloquée à 2.000 **et** `D(x)` = `D(G(z))` (colonne `écart` ≈ 0) → **D mort** : il ignore son entrée.
  Baisse `--lr_d` (1e-4) ou `--ch 32`. Ne monte surtout pas `--lr_d`.
- Perte D proche de 2.0 mais `écart` qui bouge → G gagne / D trop faible : augmente `--lr_d`.
- Les pertes d'un GAN ne mesurent pas la qualité : juge sur les grilles (ou un FID).

### Durée indicative (RTX 5060, 64×64, batch 64)
Premiers visages reconnaissables vers 5–10k itérations, bonne qualité vers 40–60k.
