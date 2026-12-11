"""Outils communs : configuration, graine, chemins, métriques, protocole leave-one-fruit-out."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold


# --------------------------------------------------------------------------- config
def load_config(path="configs/config.yaml", **overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def wdir(cfg, *parts):
    """Chemin dans le dossier de travail (créé si besoin)."""
    p = Path(cfg["work_dir"]).joinpath(*parts)
    (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def load_meta(cfg):
    return pd.read_csv(wdir(cfg, "metadata.csv"))


def has_features(cfg, name):
    return (wdir(cfg, "features", f"{name}.npy").exists() or
            (Path(cfg["work_dir"]) / "features" / name).is_dir() or
            (name == "classic" and wdir(cfg, "features", "classic.npz").exists()))


def load_features(cfg, name, fruit=None):
    """Charge un jeu de caractéristiques (aligné sur metadata.csv).
    Si des caractéristiques propres à un pli existent (ex. autoencodeur entraîné sans le fruit
    test), on charge celles du pli « fruit »."""
    fold_dir = Path(cfg["work_dir"]) / "features" / name
    if fold_dir.is_dir():
        if fruit is None:
            fruit = sorted(p.stem for p in fold_dir.glob("*.npy"))[0]
        return np.load(fold_dir / f"{fruit}.npy").astype(np.float32)
    if name == "classic":
        d = np.load(wdir(cfg, "features", "classic.npz"))
        return np.hstack([d[b] for b in cfg["classic"]["blocks"]]).astype(np.float32)
    return np.load(wdir(cfg, "features", f"{name}.npy")).astype(np.float32)


# --------------------------------------------------------------------------- métriques
def compute_metrics(y_true, y_pred, n_classes=3):
    f1s = f1_score(y_true, y_pred, average=None, labels=list(range(n_classes)), zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)),
                             zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        **{f"f1_class{c}": f for c, f in enumerate(f1s)},
    }


class ResultLogger:
    """Enregistre une ligne par (méthode, fruit test) + les prédictions pour l'analyse d'erreurs."""

    def __init__(self, cfg, experiment):
        self.cfg, self.experiment = cfg, experiment
        self.rows, self.preds = [], []

    def log(self, method, test_fruit, y_true, y_pred, idx, extra=None):
        m = compute_metrics(y_true, y_pred, len(self.cfg["qualities"]))
        row = {"experiment": self.experiment, "method": method, "test_fruit": test_fruit, **m,
               **(extra or {})}
        self.rows.append(row)
        self.preds.append(pd.DataFrame({"method": method, "idx": idx, "y_true": y_true,
                                        "y_pred": y_pred}))
        print(f"  [{method:<32}] test={test_fruit:<12} macro-F1={m['macro_f1']:.3f} "
              f"bal-acc={m['balanced_acc']:.3f}" +
              ("" if not extra else "  " + json.dumps({k: round(v, 3) for k, v in extra.items()})))

    def save(self):
        res = pd.DataFrame(self.rows)
        out = wdir(self.cfg, "results", f"{self.experiment}.csv")
        res.to_csv(out, index=False)
        pd.concat(self.preds).to_csv(wdir(self.cfg, "preds", f"{self.experiment}.csv"), index=False)
        summary = res.groupby("method")[["macro_f1", "balanced_acc", "accuracy"]].agg(["mean", "std"])
        print(f"\n=== Résumé {self.experiment} (moyenne / écart-type sur les fruits test) ===")
        print(summary.round(3).to_string())
        return res


# --------------------------------------------------------------------------- protocole
def lofo_splits(meta, fruits):
    """Leave-one-fruit-out : on entraîne sur 5 fruits, on teste sur le 6e."""
    for f in fruits:
        test = np.where(meta["fruit"].values == f)[0]
        train = np.where(meta["fruit"].values != f)[0]
        if len(test) and len(train):
            yield f, train, test


def stratified_subsample(idx, meta, n, seed):
    """Sous-échantillon stratifié par (fruit, qualité)."""
    if n is None or len(idx) <= n:
        return idx
    rng = np.random.default_rng(seed)
    sub = meta.iloc[idx]
    keys = sub["fruit"] + "_" + sub["quality"]
    frac = n / len(idx)
    out = []
    for _, grp in pd.Series(idx, index=keys.values).groupby(level=0):
        k = max(1, int(round(len(grp) * frac)))
        out.append(rng.choice(grp.values, size=min(k, len(grp)), replace=False))
    return np.sort(np.concatenate(out))


def cap_per_cell(idx, meta, cap, seed):
    """Au plus « cap » images par case (fruit x qualité)."""
    if cap is None:
        return idx
    rng = np.random.default_rng(seed)
    sub = meta.iloc[idx]
    keys = (sub["fruit"] + "_" + sub["quality"]).values
    out = []
    for k in np.unique(keys):
        g = idx[keys == k]
        out.append(g if len(g) <= cap else rng.choice(g, cap, replace=False))
    return np.sort(np.concatenate(out))


def balanced_weights(y):
    counts = np.bincount(y)
    w = len(y) / (len(counts) * np.maximum(counts, 1))
    return w[y]


def tune_and_fit(estimator, grid, X, y, groups, cfg, seed):
    """Réglage des hyperparamètres par GroupKFold *sur les fruits d'entraînement*
    (le fruit test n'est jamais vu), puis réentraînement sur tout l'entraînement."""
    if not grid:
        return estimator.fit(X, y), {}
    sub = stratified_subsample(np.arange(len(y)),
                               pd.DataFrame({"fruit": groups, "quality": y.astype(str)}),
                               cfg["tuning_subsample"], seed)
    n_groups = len(np.unique(groups[sub]))
    gs = GridSearchCV(estimator, grid, cv=GroupKFold(n_splits=min(5, n_groups)),
                      scoring="f1_macro", n_jobs=-1, refit=False)
    gs.fit(X[sub], y[sub], groups=groups[sub])
    best = clone(estimator).set_params(**gs.best_params_)
    return best.fit(X, y), gs.best_params_


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
