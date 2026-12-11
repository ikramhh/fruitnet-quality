"""Étape 9 — Famille 3 : recherche d'images par le contenu (CBIR), cours « Mesures de similarité ».

Protocole : pour chaque fruit test, les requêtes sont des images de ce fruit (jamais vu),
la base de recherche contient les images des 5 autres fruits. Une image retrouvée est
pertinente si elle a la même qualité que la requête.
Distances comparées : euclidienne (L2), Manhattan (L1), Chebyshev (L-inf), cosinus,
Mahalanobis (= euclidienne après ACP blanchie, covariance estimée sur la base), et
euclidienne sur vecteurs normalisés L2 : elle doit donner EXACTEMENT le même classement que le
cosinus, car ||a-b||^2 = 2 - 2 cos(a,b) quand ||a|| = ||b|| = 1.
Métriques : Precision@k et mAP.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler, normalize

from .utils import has_features, load_features, load_meta, lofo_splits, stratified_subsample, wdir


def average_precision(rel_sorted):
    hits = np.cumsum(rel_sorted)
    n_rel = rel_sorted.sum()
    if n_rel == 0:
        return 0.0
    return float((hits / np.arange(1, len(rel_sorted) + 1))[rel_sorted.astype(bool)].sum() / n_rel)


def rank_and_score(D, q_labels, db_labels, ks):
    order = np.argsort(D, axis=1, kind="stable")
    rel = (db_labels[order] == q_labels[:, None]).astype(np.int8)
    out = {f"P@{k}": rel[:, :k].mean() for k in ks}
    out["mAP"] = np.mean([average_precision(r) for r in rel])
    return out, order


def distance_matrices(Xq, Xdb, cfg):
    sc = StandardScaler().fit(Xdb)
    q, db = sc.transform(Xq), sc.transform(Xdb)
    pca = PCA(n_components=min(cfg["cbir"]["pca_dim"], db.shape[1], len(db) - 1), whiten=True,
              random_state=cfg["seed"]).fit(db)
    return {
        "euclidean": pairwise_distances(q, db, metric="euclidean"),
        "manhattan": pairwise_distances(q, db, metric="manhattan"),
        "chebyshev": pairwise_distances(q, db, metric="chebyshev"),
        "cosine": pairwise_distances(q, db, metric="cosine"),
        "mahalanobis_pca": pairwise_distances(pca.transform(q), pca.transform(db)),
        "euclidean_l2norm": pairwise_distances(normalize(q), normalize(db)),
    }


def run(cfg):
    meta = load_meta(cfg)
    y = meta["label"].values
    ks = cfg["cbir"]["ks"]
    rows = []
    sets = [s for s in cfg["cbir"]["feature_sets"] if has_features(cfg, s)]
    for fs in sets:
        print(f"\n--- CBIR sur {fs} ---")
        for fruit, db_idx, q_all in lofo_splits(meta, cfg["fruits"]):
            X = load_features(cfg, fs, fruit)
            q_idx = stratified_subsample(q_all, meta, cfg["cbir"]["max_queries"], cfg["seed"])
            dists = distance_matrices(X[q_idx], X[db_idx], cfg)
            orders = {}
            for dname, D in dists.items():
                scores, orders[dname] = rank_and_score(D, y[q_idx], y[db_idx], ks)
                rows.append({"features": fs, "distance": dname, "test_fruit": fruit, **scores})
            # référence « hasard » : proportion d'images pertinentes dans la base
            chance = np.mean([(y[db_idx] == lab).mean() for lab in y[q_idx]])
            rows.append({"features": fs, "distance": "hasard", "test_fruit": fruit,
                         **{f"P@{k}": chance for k in ks}, "mAP": chance})
            same = np.mean(orders["cosine"][:, :50] == orders["euclidean_l2norm"][:, :50])
            print(f"  {fruit:<12} mAP cos={rows[-4]['mAP']:.3f} L2={rows[-7]['mAP']:.3f} "
                  f"hasard={chance:.3f} "
                  f"| top-50 identique cosinus vs L2-normalisé : {same:.1%}")
    res = pd.DataFrame(rows)
    res.to_csv(wdir(cfg, "results", "cbir.csv"), index=False)
    summary = res.groupby(["features", "distance"])[[f"P@{k}" for k in ks] + ["mAP"]].mean()
    print("\n=== Résumé CBIR (moyenne sur les fruits requêtes) ===\n" + summary.round(3).to_string())
    return res
