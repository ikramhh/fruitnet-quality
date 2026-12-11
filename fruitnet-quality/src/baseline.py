"""Étape 3 — Baseline : descripteurs manuels + classifieurs classiques (cours Introduction).

Pour chaque fruit test (leave-one-fruit-out) :
  - SVM RBF et k-NN, hyperparamètres réglés par GroupKFold sur les 5 fruits d'entraînement ;
  - régression logistique et Naive Bayes (sans réglage) pour compléter la comparaison.
Ablation (--ablation) : SVM sur chaque bloc seul, puis tous les blocs + HOG.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .utils import (ResultLogger, cap_per_cell, load_features, load_meta, lofo_splits,
                    tune_and_fit, wdir)


def models():
    """(nom, estimateur, grille, plafonner_les_données)"""
    return [
        ("svm_rbf", make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
         {"svc__C": [1, 10, 100]}, True),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
         {"kneighborsclassifier__n_neighbors": [5, 15, 31]}, True),
        ("logreg", make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=3000, class_weight="balanced")),
         None, False),
        ("naive_bayes", make_pipeline(StandardScaler(), GaussianNB()), None, False),
    ]


def run(cfg, ablation=False):
    meta = load_meta(cfg)
    y, groups = meta["label"].values, meta["fruit"].values
    log = ResultLogger(cfg, "baseline_ablation" if ablation else "baseline")

    if ablation:
        d = np.load(wdir(cfg, "features", "classic.npz"))
        variants = {b: d[b] for b in ["hsv", "moments", "lbp", "glcm", "hog"]}
        variants["all"] = load_features(cfg, "classic")
        variants["all+hog"] = np.hstack([variants["all"], d["hog"]])
        for name, X in variants.items():
            for fruit, tr, te in lofo_splits(meta, cfg["fruits"]):
                tr = cap_per_cell(tr, meta, cfg["max_per_cell"], cfg["seed"])
                clf = make_pipeline(StandardScaler(),
                                    SVC(C=10, class_weight="balanced")).fit(X[tr], y[tr])
                log.log(f"svm[{name}]", fruit, y[te], clf.predict(X[te]), te)
        return log.save()

    X = load_features(cfg, "classic")
    for fruit, tr_all, te in lofo_splits(meta, cfg["fruits"]):
        for name, est, grid, capped in models():
            tr = cap_per_cell(tr_all, meta, cfg["max_per_cell"], cfg["seed"]) if capped else tr_all
            clf, params = tune_and_fit(est, grid, X[tr], y[tr], groups[tr], cfg, cfg["seed"])
            log.log(f"classic+{name}", fruit, y[te], clf.predict(X[te]), te,
                    extra={k.split("__")[-1]: v for k, v in params.items()})
    return log.save()
