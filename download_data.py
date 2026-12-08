"""
Télécharge un dataset Kaggle et copie ses images dans data/pepe.

    pip install kagglehub
    python download_data.py <owner>/<dataset-slug>

Authentification : ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token).
"""
import shutil
import sys
from pathlib import Path

import kagglehub

from pepegan.data import list_images

slug = sys.argv[1]
dest = Path(sys.argv[2] if len(sys.argv) > 2 else "data/pepe")
src = Path(kagglehub.dataset_download(slug))
dest.mkdir(parents=True, exist_ok=True)
imgs = list_images(src)
for i, p in enumerate(imgs):
    shutil.copy2(p, dest / f"{i:06d}{p.suffix.lower()}")
print(f"{len(imgs)} images copiées dans {dest}")
