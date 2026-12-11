"""Étape 2 — Descripteurs manuels (cours : Introduction + Extraction de caractéristiques).

Blocs extraits pour chaque image (redimensionnée en 128x128) :
  hsv     : histogramme couleur HSV 16x4x4 (le brunissement se lit dans la teinte/saturation)
  moments : moments de couleur (moyenne, écart-type, asymétrie) en HSV et Lab
  lbp     : histogrammes LBP uniformes à deux échelles (P=8,R=1) et (P=16,R=2) -> texture
  glcm    : propriétés de Haralick de la matrice de co-occurrence (2 distances, 4 angles)
  hog     : HOG (forme) — gardé pour l'ablation : la forme dépend du fruit, pas de la qualité
Sortie : outputs/features/classic.npz (un tableau par bloc, aligné sur metadata.csv).
"""
import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from .utils import load_meta, wdir

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def hsv_hist(hsv):
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return h / (h.sum() + 1e-8)


def color_moments(bgr, hsv):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    feats = []
    for img in (hsv, lab):
        px = img.reshape(-1, 3).astype(np.float32)
        feats += [px.mean(0), px.std(0), np.nan_to_num(skew(px, axis=0))]
    return np.concatenate(feats)


def lbp_hist(gray):
    out = []
    for P, R in [(8, 1), (16, 2)]:
        codes = local_binary_pattern(gray, P, R, method="uniform")
        h, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2))
        out.append(h / (h.sum() + 1e-8))
    return np.concatenate(out)


def glcm_feats(gray):
    q = (gray // 8).astype(np.uint8)  # 32 niveaux de gris
    m = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    # moyenne sur les 4 angles -> invariance (approximative) à la rotation
    return np.concatenate([graycoprops(m, p).mean(axis=1) for p in GLCM_PROPS])


def hog_feat(gray):
    small = cv2.resize(gray, (64, 64))
    return hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def extract_one(path, size):
    bgr = cv2.imread(path)
    if bgr is None:
        raise IOError(path)
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {"hsv": hsv_hist(hsv), "moments": color_moments(bgr, hsv), "lbp": lbp_hist(gray),
            "glcm": glcm_feats(gray), "hog": hog_feat(gray)}


def extract_all(cfg):
    meta = load_meta(cfg)
    size = cfg["classic"]["img_size"]
    feats = Parallel(n_jobs=-1, batch_size=32, verbose=5)(
        delayed(extract_one)(p, size) for p in meta["path"])
    blocks = {k: np.stack([f[k] for f in feats]).astype(np.float32) for k in feats[0]}
    np.savez(wdir(cfg, "features", "classic.npz"), **blocks)
    print("Descripteurs manuels :", {k: v.shape[1] for k, v in blocks.items()})
