"""Crée un petit faux jeu de données à l'arborescence type FruitNet, pour tester le pipeline
de bout en bout sans télécharger les vraies données. Ces images ne servent qu'au test.

    python tests/make_synthetic.py data/synthetic 20
"""
import sys
from pathlib import Path

import cv2
import numpy as np

FRUIT_COLORS = {"Apple": (40, 40, 200), "Banana": (40, 220, 230), "Guava": (60, 200, 120),
                "Lime": (50, 210, 90), "Orange": (30, 140, 245), "Pomegranate": (60, 30, 170)}
FOLDERS = {"good": "Good Quality_Fruits", "bad": "Bad Quality_Fruits", "mixed": "Mixed Qualit_Fruits"}
N_SPOTS = {"good": (0, 1), "mixed": (2, 5), "bad": (6, 14)}


def make_image(rng, color, quality, size=160):
    bg = rng.integers(120, 255, 3)
    img = np.full((size, size, 3), bg, np.uint8)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    c = (int(rng.integers(60, 100)), int(rng.integers(60, 100)))
    axes = (int(rng.integers(35, 55)), int(rng.integers(30, 50)))
    col = np.clip(np.array(color) + rng.integers(-25, 25, 3), 0, 255)
    if quality == "bad":
        col = (col * 0.6 + np.array([20, 50, 80]) * 0.4)       # brunissement
    cv2.ellipse(img, c, axes, int(rng.integers(0, 180)), 0, 360, tuple(int(v) for v in col), -1)
    for _ in range(rng.integers(*N_SPOTS[quality]) if N_SPOTS[quality][1] > 1 else 0):
        p = (int(c[0] + rng.integers(-25, 25)), int(c[1] + rng.integers(-25, 25)))
        cv2.circle(img, p, int(rng.integers(3, 9)), (20, 40, 60), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def main(out, n_per_cell):
    rng = np.random.default_rng(0)
    out = Path(out)
    for q, folder in FOLDERS.items():
        for fruit, color in FRUIT_COLORS.items():
            d = out / folder / (f"{fruit}_{q.capitalize()}" if q != "mixed" else fruit)
            d.mkdir(parents=True, exist_ok=True)
            n = n_per_cell // 2 if q == "mixed" else n_per_cell     # classe minoritaire
            for i in range(n):
                cv2.imwrite(str(d / f"{fruit}_{q}_{i:04d}.jpg"), make_image(rng, color, q))
    # un doublon exact pour vérifier le dédoublonnage
    src = next((out / FOLDERS["good"]).rglob("*.jpg"))
    (out / FOLDERS["good"] / "Apple_Good" / "duplicate.jpg").write_bytes(src.read_bytes())
    print(f"Jeu synthétique créé dans {out}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
