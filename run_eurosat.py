"""
Script pour utiliser le dataset EuroSAT avec le modèle CNN

EuroSAT est un dataset de 27,000 images Sentinel-2 avec 10 classes :
- AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
  Pasture, PermanentCrop, Residential, River, SeaLake

Référence: https://github.com/phelber/EuroSAT
"""

import os
import sys

# Ajouter le dossier src au path
sys.path.append('src')

from download_eurosat import download_eurosat, prepare_eurosat_labels
from train import train
from evaluate import evaluate_model, print_evaluation_results, save_evaluation_results
from model import create_model
from torch.utils.data import DataLoader
from data_preprocessing import Sentinel2Dataset
import torch


def main():
    """Exécute le pipeline complet avec EuroSAT"""
    print("=" * 60)
    print("DETECTION DE CULTURES AVEC EUROSAT DATASET")
    print("=" * 60)
    
    # Paramètres - OPTIMISÉS POUR 90% DE PRÉCISION
    eurosat_dir = "data/eurosat"
    version = "rgb"  # ou "ms" pour multispectral (13 canaux)
    num_classes = 10  # EuroSAT a 10 classes
    num_epochs = 50  # Augmenté pour meilleure précision
    batch_size = 64  # Batch size optimisé
    max_samples_per_class = 2000  # Utiliser plus de données (2000 par classe = 20000 total)
    
    # 1. Télécharger EuroSAT
    print("\n[1/5] Téléchargement du dataset EuroSAT...")
    print("-" * 60)
    data_dir = download_eurosat(eurosat_dir, version=version)
    
    if data_dir is None:
        print("\nErreur: Impossible de télécharger EuroSAT.")
        print("Veuillez télécharger manuellement depuis:")
        print("  https://zenodo.org/record/7711810")
        print(f"Et extraire dans: {eurosat_dir}")
        return
    
    # Trouver le dossier avec les classes
    # EuroSAT est organisé avec des dossiers par classe
    class_dirs = [d for d in os.listdir(data_dir) 
                 if os.path.isdir(os.path.join(data_dir, d)) 
                 and not d.startswith('.')]
    
    if not class_dirs:
        # Chercher plus profondément
        for root, dirs, files in os.walk(data_dir):
            if any(f.endswith(('.jpg', '.jpeg', '.tif')) for f in files[:5]):
                data_dir = root
                class_dirs = [d for d in os.listdir(data_dir) 
                            if os.path.isdir(os.path.join(data_dir, d))]
                break
    
    print(f"Dataset trouvé dans: {data_dir}")
    print(f"Classes trouvées: {len(class_dirs)}")
    
    # 2. Préparer les labels (avec limitation du nombre d'échantillons)
    print("\n[2/5] Préparation des labels...")
    print("-" * 60)
    
    # Charger les labels avec limitation
    class_names = [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
    ]
    
    labels = []
    image_files = []
    
    # Limiter le nombre d'échantillons par classe
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        
        images = sorted([f for f in os.listdir(class_dir) 
                        if f.endswith(('.jpg', '.jpeg', '.tif', '.tiff', '.png'))])
        
        # Prendre seulement max_samples_per_class images
        images = images[:max_samples_per_class]
        
        for img in images:
            labels.append(class_idx)
            image_files.append(os.path.join(class_name, img))
    
    if len(labels) == 0:
        print("Erreur: Aucune image trouvée dans le dataset.")
        return
    
    print(f"[OK] {len(labels)} images sélectionnées (limité à {max_samples_per_class} par classe)")
    print(f"[OK] {len(class_names)} classes")
    
    # 3. Entraîner le modèle
    print("\n[3/5] Entraînement du modèle...")
    print("-" * 60)
    
    # Adapter le nombre de canaux selon la version
    input_channels = 3 if version == "rgb" else 13
    
    # Créer un fichier temporaire avec les labels limités
    import tempfile
    temp_labels_file = os.path.join(data_dir, 'labels_limited.txt')
    with open(temp_labels_file, 'w') as f:
        for label in labels:
            f.write(f"{label}\n")
    
    model, history = train(
        data_dir=data_dir,
        labels=labels,
        num_classes=num_classes,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=0.001,
        image_files=image_files  # Passer les fichiers limités
    )
    print("[OK] Entraînement terminé")
    
    # 4. Évaluer le modèle
    print("\n[4/5] Évaluation du modèle...")
    print("-" * 60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Créer le DataLoader de test avec les mêmes fichiers limités
    test_dataset = Sentinel2Dataset(
        data_dir=data_dir,
        labels=labels,
        image_files=image_files,  # Utiliser les fichiers limités
        transform=None,
        patch_size=64
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Données de test : {len(test_dataset)} échantillons")
    
    # Évaluer
    results = evaluate_model(model, test_loader, device, class_names=class_names)
    print_evaluation_results(results)
    
    # 5. Sauvegarder les résultats
    print("\n[5/5] Sauvegarde des résultats...")
    print("-" * 60)
    save_evaluation_results(results, output_dir="results")
    print("[OK] Résultats sauvegardés dans le dossier 'results'")
    
    print("\n" + "=" * 60)
    print("PIPELINE EUROSAT TERMINE AVEC SUCCES !")
    print("=" * 60)
    print("\nFichiers générés :")
    print(f"  - Modèle : models/best_model.pth")
    print(f"  - Historique : results/training_history.json")
    print(f"  - Matrice de confusion : results/confusion_matrix.png")
    print(f"  - Métriques : results/evaluation_metrics.txt")
    print(f"\nDataset EuroSAT utilisé : {len(labels)} images, {num_classes} classes")


if __name__ == '__main__':
    main()

