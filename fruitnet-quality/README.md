# Évaluation de la qualité des fruits et généralisation à des fruits jamais vus

Projet du module **Reconnaissance de Formes** — Master 2 I2A, Université M'hamed Bougara de Boumerdès (Dr. Touazi).
Réalisé par **BELLIL Ikram** et **MERABIA Meriem** — 2026-2027.

## Contenu du dépôt

| Dossier / fichier | Contenu |
|---|---|
| `src/`, `run.py`, `configs/` | Code du pipeline (une étape par module) |
| `app.py` | Démo : photo d'un fruit → qualité prédite + images similaires |
| `notebooks/fruit.ipynb` | Exécution complète du pipeline sur Google Colab (GPU T4), avec toutes les sorties |
| `notebooks/fruit_final.ipynb` | Présentation propre et analyse des résultats (section par famille) |
| `resultats/` | Tableaux de résultats (CSV), prédictions par image (`preds/`) et figures (`figures/`) |
| `rapport/` | Rapport final (Word et PDF) |
| `tools/`, `GUIDE_PC.md` | Réexécution sur un PC sans GPU |

## Résultats principaux (macro-F1 moyen sur les 6 fruits jamais vus)

| Partie | Meilleure méthode | Score |
|---|---|---|
| Baseline | Descripteurs manuels + SVM | 0,691 |
| Famille 1 — représentations apprises | ResNet-50 affiné | 0,724 |
| Famille 2 — méthodes d'ensemble | Stacking (manuel + DINOv2) | **0,740** |
| Famille 3 — CBIR | DINOv2 + cosinus | mAP 0,554 (hasard 0,437) |


**Question étudiée :** un modèle reconnaît-il la qualité (bon / mixte / mauvais) d'un fruit
**qu'il n'a jamais vu** pendant l'entraînement ?

## Données

FruitNet — Meshram & Patil, *Data in Brief* 40 (2022) 107686, Mendeley Data
DOI 10.17632/b6fftwbr2v.3, licence CC BY 4.0. 19 526 images (15 549 après dédoublonnage), 6 fruits (pomme, banane,
goyave, citron vert, orange, grenade) × 3 qualités, fonds et éclairages variés.
Difficultés : classes déséquilibrées (« mixte » minoritaire) et ambiguës (mixte / mauvais).

## Protocole

- **Leave-one-fruit-out** : entraînement sur 5 fruits, test sur le 6ᵉ, répété pour les 6 fruits.
  Aucune image du fruit test n'est utilisée pour l'entraînement ni pour le réglage.
- Réglage des hyperparamètres par **GroupKFold** sur les fruits d'entraînement uniquement.
- Dédoublonnage préalable par hash perceptuel ; graine fixe (42) ; configuration sauvegardée
  dans `outputs/config_used.json`.
- Métriques : **macro-F1** (principale), accuracy équilibrée, accuracy, matrices de confusion ;
  Precision@k et mAP pour le CBIR.

## Méthodes (familles imposées par le sujet)

| Partie | Méthodes | Fichier |
|---|---|---|
| Baseline | histogramme HSV, moments de couleur, LBP, GLCM (+ HOG en ablation) → SVM, k-NN, régression logistique, Naive Bayes | `src/features_classic.py`, `src/baseline.py` |
| **F1 Représentations apprises** | autoencodeur convolutif ; ResNet-50 et ViT-B/16 (supervisés ImageNet) ; DINOv2 ViT-S/14 et MAE ViT-B/16 (auto-supervisés) ; sonde linéaire, sonde k-NN, fine-tuning de ResNet-50 | `src/features_deep.py`, `src/autoencoder.py`, `src/probes.py`, `src/finetune.py` |
| **F2 Ensembles** | Random Forest (erreur OOB), AdaBoost, XGBoost, stacking avec prédictions out-of-fold (GroupKFold par fruit) | `src/ensembles.py` |
| **F3 Module spécialisé** | CBIR : euclidienne, Manhattan, Chebyshev, cosinus, Mahalanobis ; Precision@k, mAP | `src/cbir.py` |
| Analyse | tableau de synthèse, ACP / t-SNE, silhouettes qualité vs fruit, matrices de confusion, galerie d'erreurs | `src/visualize.py` |
| Démo | photo → qualité prédite + fruits similaires (Gradio) | `app.py` |

## Utilisation

```bash
pip install -r requirements.txt
# FruitNet décompressé dans data/FruitNet (ou --data_root ...)
python run.py --step all                 # tout le pipeline
python run.py --step baseline --ablation # une étape
python run.py --step final && python app.py --share   # démo
```

Étapes : `data → classic → baseline → deep → autoencoder → probes → finetune → ensembles → cbir → viz → final`.
Les résultats sont dans `outputs/results/` (CSV + `summary.md`) et les figures dans `outputs/figures/`.

Test rapide sans les vraies données (CPU, quelques minutes) :

```bash
python tests/make_synthetic.py data/synthetic 20
python run.py --config tests/config_test.yaml --step all
```

Pour exécuter le projet sur un PC personnel (sans GPU, en réutilisant les représentations calculées sur Colab) : voir **GUIDE_PC.md**.
Outils : `tools/remap_metadata.py` (adapter les chemins des images) et `tools/compare_results.py` (comparer ses résultats à ceux de Colab).
