"""Étape 7 — Famille 1 : fine-tuning de ResNet-50 (cours « Extraction », stratégie 2).

On dégèle seulement le dernier bloc (layer4) + une nouvelle tête à 3 classes, avec un petit
learning rate pour le backbone. Perte d'entropie croisée pondérée (classes déséquilibrées).
Augmentations : recadrage, symétries, rotation, luminosité/contraste. Volontairement PAS de
variation de teinte ni de saturation : la couleur (brunissement) est un indice de qualité.
Question étudiée : le fine-tuning améliore-t-il la qualité sur un fruit jamais vu, ou
apprend-il surtout à reconnaître les 5 fruits d'entraînement ?
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .features_deep import IMAGENET_MEAN, IMAGENET_STD, ImageDataset, eval_transform, load_backbone
from .utils import ResultLogger, load_meta, lofo_splits, set_seed


def train_transform(size):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(), T.RandomRotation(20),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def build_model(cfg, n_classes):
    m = load_backbone("resnet50", cfg["deep"]["pretrained"])
    for p in m.parameters():
        p.requires_grad = False
    for p in m.layer4.parameters():
        p.requires_grad = True
    m.fc = nn.Linear(2048, n_classes)
    return m


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def run(cfg):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta(cfg)
    y, paths = meta["label"].values, meta["path"].values
    fc, dc = cfg["finetune"], cfg["deep"]
    n_classes = len(cfg["qualities"])
    log = ResultLogger(cfg, "finetune")

    for fruit, tr, te in lofo_splits(meta, cfg["fruits"]):
        model = build_model(cfg, n_classes).to(device)
        opt = torch.optim.AdamW([
            {"params": model.layer4.parameters(), "lr": fc["lr_backbone"]},
            {"params": model.fc.parameters(), "lr": fc["lr_head"]}], weight_decay=1e-4)
        counts = np.bincount(y[tr], minlength=n_classes)
        weights = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=weights.to(device))
        scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
        train_dl = DataLoader(ImageDataset(paths[tr], y[tr], train_transform(dc["img_size"])),
                              batch_size=fc["batch_size"], shuffle=True,
                              num_workers=dc["num_workers"], drop_last=len(tr) > fc["batch_size"])
        test_dl = DataLoader(ImageDataset(paths[te], y[te], eval_transform(dc["img_size"])),
                             batch_size=dc["batch_size"], num_workers=dc["num_workers"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=fc["epochs"] * len(train_dl))

        for ep in range(fc["epochs"]):
            model.train()
            model.apply(lambda m: m.eval() if isinstance(m, nn.BatchNorm2d) and
                        not any(p.requires_grad for p in m.parameters()) else None)
            total = 0.0
            for x, t in train_dl:
                x, t = x.to(device), t.to(device)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = crit(model(x), t)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * len(x)
            print(f"    [{fruit}] époque {ep + 1}/{fc['epochs']} perte={total / len(tr):.4f}")

        # Pas de sélection d'époque sur le fruit test : on évalue le modèle final uniquement.
        log.log("resnet50+finetune_layer4", fruit, y[te], predict(model, test_dl, device), te)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return log.save()
