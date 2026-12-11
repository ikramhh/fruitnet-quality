"""Étape 5 — Famille 1 : évaluation des représentations par sonde linéaire et sonde k-NN.

Chapitre VI : on gèle l'encodeur f_theta et on entraîne seulement un classifieur linéaire
(régression logistique) sur z = f_theta(x). La sonde k-NN (cosinus) mesure si les voisins
dans l'espace de représentation ont la même qualité.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from .utils import (ResultLogger, has_features, load_features, load_meta, lofo_splits,
                    tune_and_fit)


def linear_probe():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced")), \
        {"logisticregression__C": [0.01, 0.1, 1.0]}


def knn_probe():
    # vecteurs normalisés L2 -> la distance euclidienne classe comme le cosinus
    return make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=20, weights="distance")), None


def available_sets(cfg):
    return [n for n in ["autoencoder"] + list(cfg["deep"]["backbones"]) if has_features(cfg, n)]


def run(cfg, feature_sets=None):
    meta = load_meta(cfg)
    y, groups = meta["label"].values, meta["fruit"].values
    log = ResultLogger(cfg, "probes")
    for name in feature_sets or available_sets(cfg):
        print(f"\n--- {name} ---")
        for fruit, tr, te in lofo_splits(meta, cfg["fruits"]):
            X = load_features(cfg, name, fruit)
            for probe, (est, grid) in [("linear", linear_probe()), ("knn", knn_probe())]:
                clf, params = tune_and_fit(est, grid, X[tr], y[tr], groups[tr], cfg, cfg["seed"])
                log.log(f"{name}+{probe}_probe", fruit, y[te], clf.predict(X[te]), te,
                        extra={k.split("__")[-1]: v for k, v in params.items()})
    return log.save()
