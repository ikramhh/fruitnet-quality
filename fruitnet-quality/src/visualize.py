"""Étape 10 — Visualisations et tableau de synthèse pour le rapport.

  - tableau récapitulatif (moyenne ± écart-type sur les 6 fruits test) -> results/summary.md
  - diagramme en barres du macro-F1 par méthode, carte méthode x fruit test
  - matrices de confusion (cumulées sur les 6 plis) des meilleures méthodes
  - ACP et t-SNE de chaque espace de représentation, colorés par qualité ET par fruit,
    + score de silhouette : l'espace est-il organisé par qualité ou par fruit ?
  - galerie d'erreurs de la meilleure méthode
"""
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler

from .utils import has_features, load_features, load_meta, stratified_subsample, wdir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILY = {"baseline": "Baseline (manuel)", "probes": "F1 Représentations apprises",
          "finetune": "F1 Représentations apprises", "ensembles": "F2 Ensembles"}


def load_results(cfg):
    frames = []
    for exp in FAMILY:
        p = wdir(cfg, "results", f"{exp}.csv")
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames) if frames else None


def summary_table(cfg, res):
    s = res.groupby(["experiment", "method"]).agg(
        macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        balanced_acc=("balanced_acc", "mean"), accuracy=("accuracy", "mean")).reset_index()
    s["famille"] = s["experiment"].map(FAMILY)
    s = s.sort_values("macro_f1", ascending=False)
    lines = ["| Famille | Méthode | Macro-F1 | Acc. équilibrée | Accuracy |", "|---|---|---|---|---|"]
    for _, r in s.iterrows():
        lines.append(f"| {r.famille} | {r.method} | {r.macro_f1:.3f} ± {r.macro_f1_std:.3f} | "
                     f"{r.balanced_acc:.3f} | {r.accuracy:.3f} |")
    cb = wdir(cfg, "results", "cbir.csv")
    if cb.exists():
        c = pd.read_csv(cb).groupby(["features", "distance"]).mean(numeric_only=True).reset_index()
        cols = [k for k in c.columns if k.startswith("P@")] + ["mAP"]
        lines += ["", "**F3 — CBIR** (requêtes = fruit non vu, base = 5 autres fruits)", "",
                  "| Caractéristiques | Distance | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        for _, r in c.sort_values(["features", "mAP"], ascending=[True, False]).iterrows():
            lines.append(f"| {r.features} | {r.distance} | " +
                         " | ".join(f"{r[k]:.3f}" for k in cols) + " |")
    md = "\n".join(lines)
    wdir(cfg, "results", "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return s


def bar_and_heatmap(cfg, res, s):
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(s) + 1.5))
    colors = {"Baseline (manuel)": "#888888", "F1 Représentations apprises": "#3b6fb6",
              "F2 Ensembles": "#d9822b"}
    ss = s.iloc[::-1]
    ax.barh(ss["method"], ss["macro_f1"], xerr=ss["macro_f1_std"],
            color=[colors[f] for f in ss["famille"]], alpha=0.9)
    ax.set_xlabel("Macro-F1 moyen sur les 6 fruits non vus (± écart-type)")
    ax.set_xlim(0, 1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in colors.items()],
              loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(wdir(cfg, "figures", "macro_f1_par_methode.png"), dpi=130)
    plt.close(fig)

    piv = res.pivot_table(index="method", columns="test_fruit", values="macro_f1")
    piv = piv.loc[s["method"]]
    fig, ax = plt.subplots(figsize=(1.2 * piv.shape[1] + 4, 0.32 * len(piv) + 1.5))
    im = ax.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if piv.values[i, j] < 0.6 else "black")
    fig.colorbar(im, label="Macro-F1"); ax.set_title("Macro-F1 par fruit test (fruit jamais vu)")
    fig.tight_layout(); fig.savefig(wdir(cfg, "figures", "macro_f1_par_fruit.png"), dpi=130)
    plt.close(fig)


def confusion_matrices(cfg, s, top=4):
    labels = cfg["qualities"]
    best = s.groupby("experiment").head(1).head(top)
    fig, axes = plt.subplots(1, len(best), figsize=(4.2 * len(best), 4))
    axes = np.atleast_1d(axes)
    for ax, (_, r) in zip(axes, best.iterrows()):
        p = pd.read_csv(wdir(cfg, "preds", f"{r.experiment}.csv"))
        p = p[p["method"] == r.method]
        cm = confusion_matrix(p["y_true"], p["y_pred"], labels=range(len(labels)), normalize="true")
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, colorbar=False,
                                                               values_format=".2f", cmap="Blues")
        ax.set_title(r.method, fontsize=9)
    fig.suptitle("Matrices de confusion normalisées (cumul des 6 fruits test)")
    fig.tight_layout(); fig.savefig(wdir(cfg, "figures", "matrices_confusion.png"), dpi=130)
    plt.close(fig)


def error_gallery(cfg, meta, s, n=12):
    r = s.iloc[0]
    p = pd.read_csv(wdir(cfg, "preds", f"{r.experiment}.csv"))
    err = p[(p["method"] == r.method) & (p["y_true"] != p["y_pred"])]
    if err.empty:
        return
    err = err.sample(min(n, len(err)), random_state=cfg["seed"])
    q = cfg["qualities"]
    cols = 6
    rows = int(np.ceil(len(err) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.6 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (_, e) in zip(np.ravel(axes), err.iterrows()):
        m = meta.iloc[int(e["idx"])]
        ax.imshow(Image.open(m["path"]).convert("RGB").resize((160, 160)))
        ax.set_title(f"{m['fruit']}\nvrai={q[int(e.y_true)]} prédit={q[int(e.y_pred)]}", fontsize=8)
    fig.suptitle(f"Exemples d'erreurs — {r.method}")
    fig.tight_layout(); fig.savefig(wdir(cfg, "figures", "galerie_erreurs.png"), dpi=120)
    plt.close(fig)


def embedding_plots(cfg, meta, n=2000):
    idx = stratified_subsample(np.arange(len(meta)), meta, n, cfg["seed"])
    sets = [s for s in ["classic", "autoencoder"] + cfg["deep"]["backbones"] if has_features(cfg, s)]
    rows = []
    for fs in sets:
        X = StandardScaler().fit_transform(load_features(cfg, fs)[idx])
        sil_q = silhouette_score(X, meta["quality"].values[idx], metric="cosine")
        sil_f = silhouette_score(X, meta["fruit"].values[idx], metric="cosine")
        rows.append({"features": fs, "silhouette_qualite": sil_q, "silhouette_fruit": sil_f})
        Xp = PCA(50 if X.shape[1] > 50 else X.shape[1], random_state=cfg["seed"]).fit_transform(X)
        proj = {"ACP": Xp[:, :2],
                "t-SNE": TSNE(2, init="pca", perplexity=min(30, len(idx) // 4),
                              random_state=cfg["seed"]).fit_transform(Xp)}
        fig, axes = plt.subplots(2, 2, figsize=(11, 10))
        for i, (pname, Z) in enumerate(proj.items()):
            for j, col in enumerate(["quality", "fruit"]):
                ax = axes[i, j]
                for v in sorted(meta[col].unique()):
                    m = meta[col].values[idx] == v
                    ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.6, label=v)
                ax.set_title(f"{pname} — couleur = {'qualité' if col == 'quality' else 'fruit'}")
                ax.legend(markerscale=3, fontsize=8)
        fig.suptitle(f"Espace {fs} — silhouette qualité={sil_q:.3f}, fruit={sil_f:.3f}")
        fig.tight_layout(); fig.savefig(wdir(cfg, "figures", f"espace_{fs}.png"), dpi=110)
        plt.close(fig)
    sil = pd.DataFrame(rows)
    sil.to_csv(wdir(cfg, "results", "silhouettes.csv"), index=False)
    print("\nSilhouettes (plus c'est haut, plus l'espace est organisé selon ce critère) :")
    print(sil.round(3).to_string(index=False))


def run(cfg):
    meta = load_meta(cfg)
    res = load_results(cfg)
    if res is not None:
        s = summary_table(cfg, res)
        bar_and_heatmap(cfg, res, s)
        confusion_matrices(cfg, s)
        error_gallery(cfg, meta, s)
    embedding_plots(cfg, meta)
    print(f"\nFigures enregistrées dans {wdir(cfg, 'figures')}")
