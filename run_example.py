"""
Script d'exemple pour tester rapidement le pipeline complet

Ce script crée des données synthétiques, entraîne le modèle,
et évalue les performances. Utile pour vérifier que tout fonctionne.
"""

import os
import sys

# Ajouter le dossier src au path
sys.path.append('src')

from data_preprocessing import create_synthetic_data
from train import train
from evaluate import evaluate_model, print_evaluation_results, save_evaluation_results
from model import create_model
from torch.utils.data import DataLoader
from data_preprocessing import Sentinel2Dataset
import torch


def main():
    """Exécute un exemple complet du pipeline"""
    print("=" * 60)
    print("EXEMPLE COMPLET : Détection de cultures par CNN")
    print("=" * 60)
    
    # Paramètres
    data_dir = "data/processed"
    num_classes = 5
    num_samples_per_class = 50
    num_epochs = 10  # Réduit pour l'exemple
    batch_size = 16
    
    # 1. Créer des données synthétiques
    print("\n[1/4] Création de données synthétiques...")
    print("-" * 60)
    image_files, labels = create_synthetic_data(
        output_dir=data_dir,
        num_samples_per_class=num_samples_per_class,
        num_classes=num_classes,
        patch_size=64
    )
    print(f"[OK] {len(image_files)} images creees")
    
    # 2. Entraîner le modèle
    print("\n[2/4] Entraînement du modèle...")
    print("-" * 60)
    model, history = train(
        data_dir=data_dir,
        labels=labels,
        num_classes=num_classes,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=0.001
    )
    print("[OK] Entraînement terminé")
    
    # 3. Évaluer le modèle
    print("\n[3/4] Évaluation du modèle...")
    print("-" * 60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Créer le DataLoader de test
    test_dataset = Sentinel2Dataset(
        data_dir=data_dir,
        labels=labels,
        transform=None,
        patch_size=64
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Noms des classes
    class_names = ['Blé', 'Maïs', 'Riz', 'Soja', 'Colza'][:num_classes]
    
    # Évaluer
    results = evaluate_model(model, test_loader, device, class_names=class_names)
    print_evaluation_results(results)
    
    # 4. Sauvegarder les résultats
    print("\n[4/4] Sauvegarde des résultats...")
    print("-" * 60)
    save_evaluation_results(results, output_dir="results")
    print("[OK] Résultats sauvegardés dans le dossier 'results'")
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLET TERMINÉ AVEC SUCCÈS !")
    print("=" * 60)
    print("\nFichiers générés :")
    print("  - Modèle : models/best_model.pth")
    print("  - Historique : results/training_history.json")
    print("  - Matrice de confusion : results/confusion_matrix.png")
    print("  - Métriques : results/evaluation_metrics.txt")
    print("\nVous pouvez maintenant utiliser vos propres données Sentinel-2 !")


if __name__ == '__main__':
    main()

