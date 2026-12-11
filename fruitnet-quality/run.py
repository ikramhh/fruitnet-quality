"""Point d'entrée unique.

Exemples :
    python run.py --step all
    python run.py --step data
    python run.py --step baseline --ablation
    python run.py --step deep --backbones resnet50 dinov2_vits14

Ordre des étapes de --step all :
    data -> classic -> baseline -> deep -> autoencoder -> probes -> finetune
         -> ensembles -> cbir -> viz -> final
"""
import argparse
import json

from src.utils import Timer, load_config, set_seed, wdir

STEPS = ["data", "classic", "baseline", "deep", "autoencoder", "probes", "finetune",
         "ensembles", "cbir", "viz", "final"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=STEPS + ["all"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data_root")
    ap.add_argument("--work_dir")
    ap.add_argument("--backbones", nargs="+")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], help="étapes à sauter avec --step all")
    a = ap.parse_args()

    cfg = load_config(a.config, data_root=a.data_root, work_dir=a.work_dir)
    set_seed(cfg["seed"])
    with open(wdir(cfg, "config_used.json"), "w") as f:   # traçabilité des expériences
        json.dump(cfg, f, indent=2)

    steps = [s for s in STEPS if s not in a.skip] if a.step == "all" else [a.step]
    for step in steps:
        print(f"\n{'=' * 70}\n ÉTAPE : {step}\n{'=' * 70}")
        with Timer() as t:
            if step == "data":
                from src import data; data.build_metadata(cfg)
            elif step == "classic":
                from src import features_classic; features_classic.extract_all(cfg)
            elif step == "baseline":
                from src import baseline
                baseline.run(cfg)
                if a.ablation:
                    baseline.run(cfg, ablation=True)
            elif step == "deep":
                from src import features_deep; features_deep.extract_all(cfg, a.backbones)
            elif step == "autoencoder":
                from src import autoencoder; autoencoder.run(cfg)
            elif step == "probes":
                from src import probes; probes.run(cfg)
            elif step == "finetune":
                from src import finetune; finetune.run(cfg)
            elif step == "ensembles":
                from src import ensembles; ensembles.run(cfg)
            elif step == "cbir":
                from src import cbir; cbir.run(cfg)
            elif step == "viz":
                from src import visualize; visualize.run(cfg)
            elif step == "final":
                from src import final_model; final_model.run(cfg)
        print(f"-> étape {step} terminée en {t.s / 60:.1f} min")


if __name__ == "__main__":
    main()
