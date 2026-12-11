"""Étape 6 — Famille 1 : autoencodeur convolutif (cours « Mesures de similarité » : latent).

L'autoencodeur apprend f: X -> Z (encodeur) et g: Z -> X (décodeur) avec z = f(x), g(z) ~ x,
sans aucune étiquette. Pour respecter le protocole, il est entraîné à chaque pli uniquement
sur les images des 5 fruits d'entraînement ; les latents du pli sont ensuite évalués par
sonde linéaire (étape probes) et utilisés par le CBIR.
Sorties : outputs/features/autoencoder/<fruit_test>.npy, figures de reconstruction et
d'interpolation z_a = (1-a) z_bon + a z_mauvais.
"""
import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed

from .utils import load_meta, lofo_splits, set_seed, wdir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load_small(path, size):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def image_cache(cfg):
    size = cfg["autoencoder"]["img_size"]
    p = wdir(cfg, "cache", f"img{size}.npy")
    if p.exists():
        return np.load(p)
    meta = load_meta(cfg)
    imgs = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(_load_small)(x, size)
                                                       for x in meta["path"]))
    np.save(p, imgs)
    return imgs


class ConvAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(True))

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(True))

        # 64 -> 32 -> 16 -> 8 -> 4
        self.enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256),
                                 nn.Flatten(), nn.Linear(256 * 4 * 4, latent_dim))
        self.dec_fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(self.dec_fc(z).view(-1, 256, 4, 4))

    def forward(self, x):
        return self.decode(self.encode(x))


def to_tensor(arr):
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def encode_all(model, imgs, device, bs=512):
    model.eval()
    return torch.cat([model.encode(to_tensor(imgs[i:i + bs]).to(device)).cpu()
                      for i in range(0, len(imgs), bs)]).numpy()


def train_ae(imgs, cfg, device):
    ac = cfg["autoencoder"]
    model = ConvAE(ac["latent_dim"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=ac["lr"])
    rng = np.random.default_rng(cfg["seed"])
    for ep in range(ac["epochs"]):
        model.train()
        perm, total = rng.permutation(len(imgs)), 0.0
        for i in range(0, len(perm), ac["batch_size"]):
            x = to_tensor(imgs[perm[i:i + ac["batch_size"]]]).to(device)
            if rng.random() < 0.5:
                x = torch.flip(x, dims=[3])        # augmentation légère : symétrie
            loss = nn.functional.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        print(f"    époque {ep + 1}/{ac['epochs']}  MSE={total / len(perm):.4f}")
    return model


@torch.no_grad()
def figures(model, imgs, meta, te, fruit, cfg, device):
    model.eval()
    rng = np.random.default_rng(cfg["seed"])
    pick = rng.choice(te, size=min(8, len(te)), replace=False)
    x = to_tensor(imgs[pick]).to(device)
    rec = model(x).cpu().permute(0, 2, 3, 1).numpy()
    fig, ax = plt.subplots(2, len(pick), figsize=(2 * len(pick), 4.2))
    for j in range(len(pick)):
        ax[0, j].imshow(imgs[pick[j]]); ax[1, j].imshow(rec[j])
        ax[0, j].set_title(meta["quality"].iloc[pick[j]], fontsize=9)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    fig.suptitle(f"Autoencodeur — originaux (haut) et reconstructions (bas), fruit non vu : {fruit}")
    fig.tight_layout(); fig.savefig(wdir(cfg, "figures", f"ae_reconstructions_{fruit}.png"), dpi=120)
    plt.close(fig)

    q = meta["quality"].values[te]
    if (q == "good").any() and (q == "bad").any():
        a, b = te[q == "good"][0], te[q == "bad"][0]
        za, zb = model.encode(to_tensor(imgs[[a, b]]).to(device))
        alphas = np.linspace(0, 1, 8)
        out = model.decode(torch.stack([(1 - t) * za + t * zb for t in alphas])).cpu()
        fig, ax = plt.subplots(1, len(alphas), figsize=(2 * len(alphas), 2.4))
        for j, t in enumerate(alphas):
            ax[j].imshow(out[j].permute(1, 2, 0).numpy()); ax[j].set_title(f"α={t:.2f}", fontsize=9)
            ax[j].axis("off")
        fig.suptitle(f"Interpolation latente bon → mauvais ({fruit})")
        fig.tight_layout(); fig.savefig(wdir(cfg, "figures", f"ae_interpolation_{fruit}.png"), dpi=120)
        plt.close(fig)


def run(cfg):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, imgs = load_meta(cfg), image_cache(cfg)
    for k, (fruit, tr, te) in enumerate(lofo_splits(meta, cfg["fruits"])):
        print(f"  Autoencodeur, pli test={fruit} (entraîné sur {len(tr)} images, sans étiquettes)")
        model = train_ae(imgs[tr], cfg, device)
        np.save(wdir(cfg, "features", "autoencoder", f"{fruit}.npy"), encode_all(model, imgs, device))
        if k == 0:
            figures(model, imgs, meta, te, fruit, cfg, device)
