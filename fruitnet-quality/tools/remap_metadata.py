"""Adapte metadata.csv (créé sur Colab) aux chemins des images sur TON ordinateur.

Les caractéristiques (features/*.npy) sont alignées ligne par ligne sur metadata.csv :
on ne régénère donc PAS ce fichier, on remplace seulement le début des chemins.

    python tools/remap_metadata.py --new_root "C:/Users/moi/fruitnet/data/FruitNet"
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--metadata", default="outputs/metadata.csv")
ap.add_argument("--old_root", default="/content/data/FruitNet")
ap.add_argument("--new_root", required=True, help="dossier où tu as décompressé FruitNet")
a = ap.parse_args()

meta = pd.read_csv(a.metadata)
new_root = Path(a.new_root).resolve()
if not meta["path"].iloc[0].startswith(a.old_root):
    print("Les chemins ne commencent pas par", a.old_root, "— déjà adaptés ?", meta["path"].iloc[0])
else:
    meta["path"] = [str(new_root / Path(p).relative_to(a.old_root)) for p in meta["path"]]
    meta.to_csv(a.metadata, index=False)
missing = sum(not Path(p).exists() for p in meta["path"])
print(f"{len(meta)} images dans metadata.csv, {missing} introuvables sur ce PC.")
print("OK : chemins adaptés." if missing == 0 else "ATTENTION : vérifie --new_root (dossier FruitNet décompressé).")
