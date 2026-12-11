"""Étape 4 — Famille 1 : extraction d'embeddings avec des encodeurs pré-entraînés gelés.

Cours « Extraction de caractéristiques » (backbone gelé = Option 1) et chapitre VI (auto-supervisé).
  resnet50       : CNN supervisé sur ImageNet (sortie après global average pooling, 2048-d)
  vit_b16        : Vision Transformer supervisé sur ImageNet (token CLS, 768-d)
  dinov2_vits14  : ViT-S/14 auto-supervisé par auto-distillation, DINOv2 (token CLS, 384-d)
  mae_vitb16     : ViT-B/16 auto-supervisé par masquage, MAE (768-d)
Choix : l'image entière est redimensionnée en 224x224 (pas de recadrage central) pour ne pas
couper les taches situées au bord du fruit.
Sortie : outputs/features/<backbone>.npy, aligné sur metadata.csv.
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm
from torchvision import transforms as T
from tqdm import tqdm

from .utils import load_meta, wdir

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def eval_transform(size=224):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class ImageDataset(Dataset):
    def __init__(self, paths, labels=None, transform=None):
        self.paths, self.labels, self.transform = list(paths), labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.transform(Image.open(self.paths[i]).convert("RGB"))
        return img, (-1 if self.labels is None else int(self.labels[i]))


def load_backbone(name, pretrained=True):
    """Retourne un module qui transforme une image en un vecteur (sans tête de classification)."""
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity()
    elif name == "vit_b16":
        m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.heads = nn.Identity()
    elif name == "dinov2_vits14":
        import timm  # poids officiels DINOv2 (LVD-142M) via timm ; entrée 224x224
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                              num_classes=0, img_size=224)
    elif name == "mae_vitb16":
        import timm
        m = timm.create_model("vit_base_patch16_224.mae", pretrained=pretrained, num_classes=0)
    else:
        raise ValueError(name)
    return m.eval()


@torch.no_grad()
def embed(model, paths, cfg, device):
    dc = cfg["deep"]
    loader = DataLoader(ImageDataset(paths, transform=eval_transform(dc["img_size"])),
                        batch_size=dc["batch_size"], num_workers=dc["num_workers"],
                        pin_memory=device.type == "cuda")
    out = []
    for x, _ in tqdm(loader, leave=False):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def extract_all(cfg, backbones=None):
    meta = load_meta(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in backbones or cfg["deep"]["backbones"]:
        print(f"Extraction {name} sur {device} ...")
        model = load_backbone(name, cfg["deep"]["pretrained"]).to(device)
        Z = embed(model, meta["path"], cfg, device)
        np.save(wdir(cfg, "features", f"{name}.npy"), Z.astype(np.float32))
        print(f"  -> {Z.shape}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
