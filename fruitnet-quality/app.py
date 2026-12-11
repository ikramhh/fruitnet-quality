"""Démo de soutenance : photo d'un fruit -> qualité prédite + images les plus similaires.

Lancer après « python run.py --step final » :
    python app.py            (ajoute --share sur Colab pour obtenir un lien public)
"""
import sys

import gradio as gr
import joblib
import numpy as np
import torch
from PIL import Image

from src.features_deep import eval_transform, load_backbone
from src.utils import load_config, wdir

cfg = load_config()
art = joblib.load(wdir(cfg, "final", "model.joblib"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backbone = load_backbone(art["backbone"], cfg["deep"]["pretrained"]).to(device)
tf = eval_transform(cfg["deep"]["img_size"])


@torch.no_grad()
def analyse(img):
    if img is None:
        return {}, []
    x = tf(Image.fromarray(img).convert("RGB")).unsqueeze(0).to(device)
    z = backbone(x).float().cpu().numpy()
    proba = art["classifier"].predict_proba(z)[0]
    zn = z / (np.linalg.norm(z) + 1e-8)
    top = np.argsort(-(art["index"] @ zn[0]))[: cfg["demo"]["n_similar"]]
    q = art["qualities"]
    gallery = [(art["paths"][i], f"{art['fruits'][i]} — {q[art['labels'][i]]}") for i in top]
    return {q[i]: float(p) for i, p in enumerate(proba)}, gallery


demo = gr.Interface(
    fn=analyse,
    inputs=gr.Image(label="Photo d'un fruit"),
    outputs=[gr.Label(label="Qualité prédite"), gr.Gallery(label="Fruits les plus similaires (CBIR)")],
    title="Évaluation de la qualité des fruits",
    description=f"Encodeur {art['backbone']} (gelé) + régression logistique ; "
                "recherche des images similaires par similarité cosinus.")

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, allowed_paths=[cfg["data_root"]])
