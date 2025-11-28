"""
Script de démonstration rapide : inference sur 10 images EuroSAT.

Ce script télécharge (si nécessaire) le dataset EuroSAT RGB, sélectionne
une image par classe (10 images), charge le modèle entraîné et affiche
les prédictions.
"""

import os
import sys
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader

# Ajouter le dossier src au path
sys.path.append("src")

from download_eurosat import download_eurosat  # noqa: E402
from data_preprocessing import Sentinel2Dataset  # noqa: E402
from model import create_model  # noqa: E402


CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def select_sample_images(
    data_dir: str,
    samples_per_class: int = 1,
) -> Tuple[List[str], List[int]]:
    """Retourne une petite sélection d'images (une par classe)."""
    image_files: List[str] = []
    labels: List[int] = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.exists(class_path):
            continue

        images = sorted(
            [
                f
                for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )
        if not images:
            continue

        for img in images[:samples_per_class]:
            image_files.append(os.path.join(class_name, img))
            labels.append(class_idx)

    return image_files, labels


def load_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """Charge le modèle entraîné depuis models/best_model.pth."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Modèle introuvable ({model_path}). Lancez d'abord run_eurosat.py pour entraîner."
        )

    model = create_model(num_classes=len(CLASS_NAMES), input_channels=3, device=device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main():
    print("=" * 60)
    print("DEMONSTRATION RAPIDE : 10 IMAGES EUROSAT")
    print("=" * 60)

    eurosat_root = "data/eurosat"
    version = "rgb"
    model_path = "models/best_model.pth"

    # 1. Télécharger EuroSAT si besoin
    data_dir = download_eurosat(eurosat_root, version=version)
    if data_dir is None:
        print("Téléchargement impossible. Merci de vérifier votre connexion.")
        return

    # 2. Sélectionner 10 images (1 par classe)
    image_files, labels = select_sample_images(data_dir, samples_per_class=1)
    if len(image_files) == 0:
        print("Aucune image trouvée. Merci de vérifier votre dataset EuroSAT.")
        return

    print(f"[OK] {len(image_files)} images sélectionnées pour la démonstration.")

    dataset = Sentinel2Dataset(
        data_dir=data_dir,
        labels=labels,
        image_files=image_files,
        transform=None,
        patch_size=64,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # 3. Charger le modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilisé : {device}")
    model = load_model(model_path, device)

    # 4. Inference
    print("\nRésultats :")
    print("-" * 60)
    correct = 0
    with torch.no_grad():
        for idx, (images, label) in enumerate(loader):
            images = images.to(device)
            label = label.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1)

            is_correct = pred.item() == label.item()
            correct += int(is_correct)

            status = "[OK]" if is_correct else "[??]"
            print(
                f"[{idx+1:02d}] "
                f"Vrai: {CLASS_NAMES[label.item()]:<22} | "
                f"Prédit: {CLASS_NAMES[pred.item()]:<22} | "
                f"Confiance: {probs[0, pred].item():.2f} | "
                f"{status}"
            )

    accuracy = correct / len(dataset) * 100
    print("-" * 60)
    print(f"Précision sur ce mini-échantillon : {accuracy:.2f}% ({correct}/{len(dataset)})")


if __name__ == "__main__":
    main()

