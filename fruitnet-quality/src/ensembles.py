"""Étape 8 — Famille 2 : méthodes d'ensemble.

  bagging  : Random Forest, avec l'erreur out-of-bag (OOB)
  boosting : AdaBoost et XGBoost
  stacking : 3 modèles de base hétérogènes, méta-modèle entraîné sur des prédictions
             out-of-fold obtenues par GroupKFold *par fruit* sur les 5 fruits d'entraînement.

Point d'analyse : l'OOB est calculée sur des images de fruits DÉJÀ VUS. La comparer au score
sur le fruit non vu mesure l'écart de généralisation.
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .utils import (ResultLogger, balanced_weights, cap_per_cell, load_features, load_meta,
                    lofo_splits)


def _xgb(cfg, n_classes):
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    return XGBClassifier(n_estimators=cfg["ensembles"]["boost_rounds"], max_depth=6,
                         learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         tree_method="hist", device=device, objective="multi:softprob",
                         num_class=n_classes, random_state=cfg["seed"], n_jobs=-1)


def single_ensembles(cfg, n_classes):
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=cfg["ensembles"]["rf_trees"], oob_score=True, n_jobs=-1,
            max_depth=25, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=cfg["seed"]),
        "adaboost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=3),
                                       n_estimators=cfg["ensembles"]["boost_rounds"],
                                       learning_rate=0.5, random_state=cfg["seed"]),
        "xgboost": _xgb(cfg, n_classes),
    }


def _scores(model, X):
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)


class Stacking:
    """Stacking avec prédictions out-of-fold (OOF).
    bases : liste de (nom, nom_du_jeu_de_caractéristiques, estimateur)."""

    def __init__(self, bases, groups_cv, seed):
        self.bases, self.groups_cv, self.seed = bases, groups_cv, seed

    def _meta_features(self, feats, fitted):
        return np.hstack([_scores(m, feats[fs]) for (_, fs, _), m in zip(self.bases, fitted)])

    def fit(self, feats, y, groups, w):
        n = len(y)
        oof = [np.zeros((n, len(np.unique(y)))) for _ in self.bases]
        for itr, iva in GroupKFold(n_splits=self.groups_cv).split(np.zeros(n), y, groups):
            for b, (_, fs, est) in enumerate(self.bases):
                m = clone(est)
                _fit(m, feats[fs][itr], y[itr], w[itr])
                oof[b][iva] = _scores(m, feats[fs][iva])
        self.meta = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, class_weight="balanced")).fit(np.hstack(oof), y)
        self.fitted = []
        for _, fs, est in self.bases:
            m = clone(est)
            _fit(m, feats[fs], y, w)
            self.fitted.append(m)
        return self

    def predict(self, feats):
        return self.meta.predict(self._meta_features(feats, self.fitted))


def _fit(model, X, y, w):
    """Passe les poids d'équilibrage des classes aux modèles qui n'ont pas class_weight."""
    if isinstance(model, (XGBClassifier, AdaBoostClassifier)):
        model.fit(X, y, sample_weight=w)
    else:
        model.fit(X, y)
    return model


def run(cfg):
    meta = load_meta(cfg)
    y, groups = meta["label"].values, meta["fruit"].values
    n_classes = len(cfg["qualities"])
    log = ResultLogger(cfg, "ensembles")
    sets = cfg["ensembles"]["feature_sets"]

    for fruit, tr_all, te in lofo_splits(meta, cfg["fruits"]):
        feats = {fs: load_features(cfg, fs, fruit) for fs in sets}
        # Plafond de cfg["max_per_cell"] images par case fruit x qualité : temps de calcul
        # raisonnable sur 2 coeurs CPU et classes moins déséquilibrées.
        tr = cap_per_cell(tr_all, meta, cfg["max_per_cell"], cfg["seed"])
        # 1) Ensembles simples sur chaque jeu de caractéristiques
        for fs in sets:
            X = feats[fs]
            for name, est in single_ensembles(cfg, n_classes).items():
                m = _fit(clone(est), X[tr], y[tr], balanced_weights(y[tr]))
                extra = {"oob_accuracy": m.oob_score_} if name == "random_forest" else None
                log.log(f"{fs}+{name}", fruit, y[te], m.predict(X[te]), te, extra=extra)

        # 2) Stacking hétérogène : SVM (manuel) + régression logistique et RF (profond)
        deep = sets[-1]
        bases = [
            ("svm", sets[0], make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced"))),
            ("logreg", deep, make_pipeline(StandardScaler(), LogisticRegression(
                C=0.1, max_iter=3000, class_weight="balanced"))),
            ("rf", deep, RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=-1,
                                                class_weight="balanced_subsample",
                                                random_state=cfg["seed"])),
        ]
        n_train_fruits = len(np.unique(groups[tr]))
        stack = Stacking(bases, groups_cv=n_train_fruits, seed=cfg["seed"])
        stack.fit({k: v[tr] for k, v in feats.items()}, y[tr], groups[tr], balanced_weights(y[tr]))
        log.log(f"stacking[{'+'.join(sets)}]", fruit, y[te],
                stack.predict({k: v[te] for k, v in feats.items()}), te)
        log.save()          # sauvegarde après chaque fruit : rien n'est perdu en cas de coupure
    return log.save()
