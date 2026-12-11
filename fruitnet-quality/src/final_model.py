"""Étape 11 — Modèle final pour la démo : embeddings du backbone choisi + régression logistique
entraînée sur les 6 fruits, et index de recherche (CBIR, cosinus) sur toute la base."""
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from .utils import load_features, load_meta, wdir


def run(cfg):
    meta = load_meta(cfg)
    name = cfg["demo"]["backbone"]
    X, y = load_features(cfg, name), meta["label"].values
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000,
                                                             class_weight="balanced")).fit(X, y)
    out = wdir(cfg, "final", "model.joblib")
    joblib.dump({"backbone": name, "classifier": clf, "qualities": cfg["qualities"],
                 "index": normalize(X).astype(np.float32), "paths": meta["path"].tolist(),
                 "fruits": meta["fruit"].tolist(), "labels": y}, out)
    print(f"Modèle de démo enregistré : {out}")
