"""Compare TES résultats (outputs/results) avec ceux obtenus sur Colab (reference_results).

    python tools/compare_results.py --ref reference_results --mine outputs/results

Petites différences (< 0,01) normales : versions de bibliothèques, nombre de coeurs CPU.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="reference_results")
ap.add_argument("--mine", default="outputs/results")
a = ap.parse_args()

for f in ["baseline", "baseline_ablation", "probes", "finetune", "ensembles"]:
    r, m = Path(a.ref, f + ".csv"), Path(a.mine, f + ".csv")
    if not (r.exists() and m.exists()):
        print(f"--- {f}: {'pas encore exécuté chez toi' if r.exists() else 'pas de référence'}")
        continue
    ref = pd.read_csv(r).groupby("method")["macro_f1"].mean().rename("Colab")
    mine = pd.read_csv(m).groupby("method")["macro_f1"].mean().rename("Mon PC")
    t = pd.concat([ref, mine], axis=1)
    t["écart"] = (t["Mon PC"] - t["Colab"]).round(4)
    ok = (t["écart"].abs() < 0.01).all()
    print(f"\n=== {f} : {'IDENTIQUE (écarts < 0,01)' if ok else 'DIFFÉRENCES À REGARDER'} ===")
    print(t.round(3).to_string())

r, m = Path(a.ref, "cbir.csv"), Path(a.mine, "cbir.csv")
if r.exists() and m.exists():
    k = ["features", "distance"]
    t = pd.concat([pd.read_csv(r).groupby(k)["mAP"].mean().rename("Colab"),
                   pd.read_csv(m).groupby(k)["mAP"].mean().rename("Mon PC")], axis=1)
    t["écart"] = (t["Mon PC"] - t["Colab"]).round(4)
    print("\n=== cbir (mAP) ===\n" + t.round(3).to_string())
