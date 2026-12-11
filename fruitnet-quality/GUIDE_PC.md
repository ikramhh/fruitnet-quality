# Exécuter le projet sur son propre PC

Deux modes :

- **Mode léger (recommandé, 1 à 2 h sur un PC portable, sans GPU)** : on réutilise les représentations
  profondes déjà calculées sur Colab (`features/`), et on refait tout le reste soi-même :
  baseline, sondes, ensembles, CBIR, figures, démo.
- **Mode complet** : on recalcule aussi les réseaux de neurones. Il faut un GPU NVIDIA ;
  sur un PC sans GPU, le fine-tuning prendrait plusieurs jours.

---

## 1. Installer

1. Installer **Python 3.10 ou 3.11** (https://www.python.org, cocher « Add Python to PATH » sous Windows).
2. Décompresser `fruitnet-quality.zip`, ouvrir un terminal **dans ce dossier**, puis :

```bash
python -m venv .venv
# Windows :
.venv\Scripts\activate
# macOS / Linux :
source .venv/bin/activate

pip install -r requirements.txt
```

3. Tester l'installation en 2 minutes, sur un petit jeu d'images synthétiques :

```bash
python tests/make_synthetic.py data/synthetic 20
python run.py --config tests/config_test.yaml --step data
python run.py --config tests/config_test.yaml --step classic
python run.py --config tests/config_test.yaml --step baseline
```

Si un tableau « Résumé baseline » s'affiche, l'installation fonctionne.

## 2. Récupérer les données

1. **Images** : télécharger `FruitNetDataset.zip` (3 Go) sur
   https://data.mendeley.com/datasets/b6fftwbr2v/3 et le décompresser dans `data/FruitNet/`
   (on doit voir `data/FruitNet/Bad Quality_Fruits`, `Good Quality_Fruits`, `Mixed Qualit_Fruits`).
2. **Depuis le Google Drive** (dossier `fruitnet_outputs`, clic droit → Télécharger) :
   - `metadata.csv` → à mettre dans `outputs/metadata.csv`
   - le dossier `features/` → dans `outputs/features/`
     (`classic.npz`, `resnet50.npy`, `vit_b16.npy`, `dinov2_vits14.npy`, `mae_vitb16.npy`, `autoencoder/`)
   - le dossier `results/` → dans **`reference_results/`** (ce sont les résultats de Colab, pour comparer)
3. Adapter les chemins des images à ton PC :

```bash
python tools/remap_metadata.py --new_root data/FruitNet
```

Il doit afficher « 0 introuvables ». Important : ne PAS relancer `--step data`, car les
fichiers `features/` sont alignés ligne par ligne sur ce `metadata.csv`.

## 3. Exécuter (mode léger)

| Ordre | Commande | Durée indicative (PC 4–8 cœurs) | Ce que ça refait |
|---|---|---|---|
| 1 | `python run.py --step classic` | 5–15 min | Descripteurs manuels (couleur, LBP, GLCM, HOG) |
| 2 | `python run.py --step baseline --ablation` | 10–20 min | Baseline + ablation |
| 3 | `python run.py --step probes` | 15–30 min | Famille 1 : sondes linéaire et k-NN |
| 4 | `python run.py --step ensembles` | 20–60 min | Famille 2 : RF (OOB), AdaBoost, XGBoost, stacking |
| 5 | `python run.py --step cbir` | 5–10 min | Famille 3 : recherche d'images similaires |
| 6 | `python run.py --step viz` | 5 min | Figures + `outputs/results/summary.md` |
| 7 | `python run.py --step final` puis `python app.py` | 2 min | Démo (ouvrir http://127.0.0.1:7860) |

Le fine-tuning (`--step finetune`) et l'extraction des réseaux (`--step deep`) demandent un GPU :
en mode léger, on reprend `finetune.csv` depuis `reference_results/`.

## 4. Vérifier que tu retrouves les mêmes résultats

```bash
python tools/compare_results.py --ref reference_results --mine outputs/results
```

Pour chaque méthode : score Colab, score sur ton PC, écart. Des écarts < 0,01 sont normaux
(versions de bibliothèques, nombre de cœurs). Un écart plus grand → noter la méthode et en parler.

## 5. Où est chaque approche dans le code

| Partie | Fichier | Fonction à savoir expliquer |
|---|---|---|
| Données, dédoublonnage, leave-one-fruit-out | `src/data.py`, `src/utils.py` | `build_metadata`, `lofo_splits`, `tune_and_fit` |
| Baseline | `src/features_classic.py`, `src/baseline.py` | `extract_one`, `models` |
| Famille 1 | `src/features_deep.py`, `src/autoencoder.py`, `src/probes.py`, `src/finetune.py` | `load_backbone`, `ConvAE`, `linear_probe`, `build_model` |
| Famille 2 | `src/ensembles.py` | `single_ensembles`, classe `Stacking` |
| Famille 3 | `src/cbir.py` | `distance_matrices`, `average_precision` |
| Figures | `src/visualize.py` | `embedding_plots` (silhouettes) |
