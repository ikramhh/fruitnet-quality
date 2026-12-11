"""Étape 1 — Données : inventaire de FruitNet, dédoublonnage, plis leave-one-fruit-out.

Sortie : outputs/metadata.csv (une ligne par image conservée : path, fruit, quality, label).
Toutes les autres étapes utilisent l'ordre des lignes de ce fichier.
"""
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from .utils import lofo_splits, wdir

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# "mix" couvre "Mixed" et la faute "Mixed Qualit_Fruits" du jeu original
QUALITY_KEYS = [("good", "good"), ("bad", "bad"), ("mix", "mixed")]


def parse_labels(path, fruits):
    """Déduit (fruit, qualité) des noms de dossiers, sans supposer une arborescence fixe."""
    # le dossier "Mixed" de FruitNet nomme le citron vert "Lemon" au lieu de "Lime"
    parts = [p.lower().replace("lemon", "lime") for p in Path(path).parts[:-1]]
    quality = fruit = None
    for part in reversed(parts):
        if quality is None:
            quality = next((q for key, q in QUALITY_KEYS if key in part), None)
        if fruit is None:
            fruit = next((f for f in fruits if f in part), None)
    return fruit, quality


def _phash(path):
    try:
        with Image.open(path) as im:
            return str(imagehash.phash(im.convert("RGB")))
    except Exception:
        return None  # image illisible


def build_metadata(cfg):
    root = Path(cfg["data_root"])
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"Aucune image trouvée sous {root.resolve()}")

    rows = []
    for p in files:
        fruit, quality = parse_labels(p.relative_to(root), cfg["fruits"])
        if fruit and quality:
            rows.append({"path": str(p), "fruit": fruit, "quality": quality})
    meta = pd.DataFrame(rows)
    print(f"{len(files)} fichiers image, {len(meta)} avec fruit + qualité reconnus.")

    # --- dédoublonnage par hash perceptuel -------------------------------------------
    meta["phash"] = Parallel(n_jobs=-1)(delayed(_phash)(p) for p in meta["path"])
    n_unreadable = meta["phash"].isna().sum()
    meta = meta.dropna(subset=["phash"])
    meta["key"] = meta["fruit"] + "/" + meta["quality"]
    groups = meta.groupby("phash")["key"].nunique()
    conflicting = set(groups[groups > 1].index)        # même image, étiquettes différentes
    n_before = len(meta)
    meta = meta[~meta["phash"].isin(conflicting)].drop_duplicates("phash")
    print(f"Illisibles : {n_unreadable} | doublons retirés : {n_before - len(meta)} "
          f"(dont {len(conflicting)} images aux étiquettes contradictoires)")

    meta["label"] = meta["quality"].map({q: i for i, q in enumerate(cfg["qualities"])})
    meta = meta.drop(columns=["key"]).reset_index(drop=True)
    meta.to_csv(wdir(cfg, "metadata.csv"), index=False)

    table = pd.crosstab(meta["fruit"], meta["quality"], margins=True)[cfg["qualities"] + ["All"]]
    print("\nRépartition après nettoyage :\n" + table.to_string())
    table.to_csv(wdir(cfg, "results", "dataset_counts.csv"))

    print("\nPlis leave-one-fruit-out :")
    for f, tr, te in lofo_splits(meta, cfg["fruits"]):
        print(f"  test={f:<12} train={len(tr):>6} test={len(te):>5}")
    return meta
