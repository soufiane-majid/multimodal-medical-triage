"""model_utils.py — Chargement du modèle DenseNet121 + prédiction.

Ce fichier fait 2 choses :
1. Charger le modèle fine-tuné (densenet121_weighted.pth) avec sa tête Dropout(0.30).
2. Prétraiter une image et prédire les 14 pathologies.

Le prétraitement suit EXACTEMENT celui de l'entraînement :
    PIL "L" (niveaux de gris) -> Resize(256,256) -> CenterCrop(224,224)
    -> ToTensor() (division par 255) -> répéter sur 3 canaux -> Normalisation ImageNet.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# --------------------------------------------------------------------------- #
# Chemins et constantes (à adapter si vous déplacez les fichiers)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "densenet121_weighted.pth"
THRESHOLDS_PATH = BASE_DIR / "models" / "thresholds.json"

# Les 14 pathologies (ordre canonique de ChestX-ray14).
CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]

# Normalisation ImageNet (utilisée pendant l'entraînement).
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(device: str = "cpu"):
    """Construit le DenseNet121 (tête Dropout 0.30 + Linear) et charge les poids.

    Le fichier .pth peut être soit un state_dict (dictionnaire de poids),
    soit le modèle complet : on gère les deux cas.
    """
    model = models.densenet121(weights=None)
    in_features = model.classifier.in_features  # 1024 pour DenseNet121
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, len(CLASSES)),
    )

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, nn.Module):
        # Le fichier contient déjà le modèle complet.
        model = checkpoint
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        # state_dict brut (OrderedDict).
        model.load_state_dict(checkpoint)

    model.to(device).eval()
    return model


def load_thresholds() -> dict:
    """Charge les seuils de décision optimaux par maladie."""
    with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Applique le prétraitement d'entraînement. Renvoie un tenseur (1, 3, 224, 224)."""
    image = image.convert("L")  # 1) niveaux de gris

    transform = T.Compose([
        T.Resize((256, 256)),    # 2) redimensionnement
        T.CenterCrop((224, 224)),# 3) recadrage centré
        T.ToTensor(),            # 4) /255 -> [0,1], forme (1, 224, 224)
    ])
    x = transform(image)
    x = x.expand(3, -1, -1)      # 5) répète le canal gris sur 3 canaux
    x = T.Normalize(MEAN, STD)(x)  # 6) normalisation ImageNet
    return x.unsqueeze(0)        # 7) ajoute la dimension "batch"


def predict(model, image: Image.Image, thresholds: dict, tta: bool = True) -> list[dict]:
    """Prédit les 14 pathologies. Renvoie une liste triée par probabilité décroissante.

    Chaque élément : {"label", "prob", "threshold", "detected"}.
    """
    x = preprocess_image(image)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        if tta:
            # TTA (test-time augmentation) : moyenne de l'image et de son miroir.
            logits = logits + model(torch.flip(x, dims=[3]))
            logits = logits / 2.0
        probs = torch.sigmoid(logits)[0]  # sigmoid -> probabilité entre 0 et 1

    results = []
    for label, p in zip(CLASSES, probs.tolist()):
        th = thresholds.get(label, 0.5)
        results.append({
            "label": label,
            "prob": round(p, 4),
            "threshold": round(th, 4),
            "detected": p >= th,
        })
    results.sort(key=lambda d: -d["prob"])
    return results
