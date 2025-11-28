"""
Script d'évaluation du modèle CNN

Ce script permet d'évaluer le modèle entraîné sur les données de test.
Il génère :
- La matrice de confusion
- Les métriques de classification (précision, rappel, F1-score)
- Des visualisations des résultats
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os
import argparse
from tqdm import tqdm

from model import CropClassificationCNN, create_model
from data_preprocessing import create_data_loaders, Sentinel2Dataset
from utils import plot_confusion_matrix, plot_training_history


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: list = None
) -> dict:
    """
    Évalue le modèle sur les données de test
    
    Args:
        model: Modèle CNN entraîné
        test_loader: DataLoader pour les données de test
        device: Device sur lequel effectuer les calculs
        class_names: Noms des classes (optionnel)
        
    Returns:
        Dictionnaire contenant les prédictions, vraies labels et métriques
    """
    model.eval()  # Mode évaluation
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    print("Évaluation du modèle sur les données de test...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Évaluation"):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Obtenir les prédictions (classe avec la plus haute probabilité)
            _, predicted = torch.max(outputs, 1)
            
            # Calculer les probabilités (softmax)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            # Stocker les résultats
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convertir en arrays numpy
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculer l'accuracy globale
    accuracy = accuracy_score(all_labels, all_predictions)
    
    # Générer le rapport de classification
    if class_names is None:
        num_classes = len(np.unique(all_labels))
        class_names = [f'Classe {i}' for i in range(num_classes)]
    
    report = classification_report(
        all_labels, all_predictions,
        target_names=class_names,
        output_dict=True
    )
    
    # Calculer la matrice de confusion
    cm = confusion_matrix(all_labels, all_predictions)
    
    results = {
        'predictions': all_predictions,
        'true_labels': all_labels,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report,
        'class_names': class_names
    }
    
    return results


def print_evaluation_results(results: dict):
    """
    Affiche les résultats de l'évaluation de manière lisible
    
    Args:
        results: Dictionnaire contenant les résultats
    """
    print("\n" + "=" * 60)
    print("RÉSULTATS DE L'ÉVALUATION")
    print("=" * 60)
    
    print(f"\nPrécision globale (Accuracy) : {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    
    print("\n" + "-" * 60)
    print("Rapport de classification détaillé :")
    print("-" * 60)
    
    # Afficher les métriques par classe
    report = results['classification_report']
    class_names = results['class_names']
    
    print(f"\n{'Classe':<15} {'Précision':<12} {'Rappel':<12} {'F1-score':<12} {'Support':<10}")
    print("-" * 60)
    
    for i, class_name in enumerate(class_names):
        if str(i) in report:
            metrics = report[str(i)]
            print(f"{class_name:<15} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                  f"{metrics['f1-score']:<12.4f} {int(metrics['support']):<10}")
    
    # Métriques globales
    print("-" * 60)
    if 'macro avg' in report:
        macro = report['macro avg']
        print(f"{'Moyenne macro':<15} {macro['precision']:<12.4f} {macro['recall']:<12.4f} "
              f"{macro['f1-score']:<12.4f} {int(macro['support']):<10}")
    
    if 'weighted avg' in report:
        weighted = report['weighted avg']
        print(f"{'Moyenne pondérée':<15} {weighted['precision']:<12.4f} {weighted['recall']:<12.4f} "
              f"{weighted['f1-score']:<12.4f} {int(weighted['support']):<10}")
    
    print("=" * 60)


def save_evaluation_results(results: dict, output_dir: str = "results"):
    """
    Sauvegarde les résultats de l'évaluation
    
    Args:
        results: Dictionnaire contenant les résultats
        output_dir: Dossier où sauvegarder les résultats
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Sauvegarder la matrice de confusion
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(
        results['confusion_matrix'],
        class_names=results['class_names'],
        save_path=cm_path
    )
    print(f"\nMatrice de confusion sauvegardée dans {cm_path}")
    
    # Sauvegarder les métriques dans un fichier texte
    metrics_path = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("RÉSULTATS DE L'ÉVALUATION\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Précision globale : {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n\n")
        f.write("Rapport de classification :\n")
        f.write("-" * 60 + "\n")
        
        from sklearn.metrics import classification_report
        report_str = classification_report(
            results['true_labels'],
            results['predictions'],
            target_names=results['class_names']
        )
        f.write(report_str)
    
    print(f"Métriques sauvegardées dans {metrics_path}")


def main():
    """Point d'entrée principal du script"""
    parser = argparse.ArgumentParser(description='Évaluation du modèle CNN')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                       help='Chemin vers le modèle sauvegardé')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Chemin vers les données de test')
    parser.add_argument('--num_classes', type=int, default=5,
                       help='Nombre de classes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Taille des batches')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Dossier pour sauvegarder les résultats')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation du device : {device}")
    
    # Charger le modèle
    print(f"\nChargement du modèle depuis {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)

    model = create_model(num_classes=args.num_classes, input_channels=3, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Modèle chargé avec succès !")
    
    if 'val_acc' in checkpoint:
        print(f"Précision de validation du modèle : {checkpoint['val_acc']:.2f}%")
    
    # Charger les données de test
    # Note : Pour simplifier, on utilise les mêmes données
    # En pratique, il faudrait avoir un dataset de test séparé
    print("\nChargement des données de test...")
    
    # Charger les labels
    labels_file = os.path.join(args.data_dir, 'labels.txt')
    if os.path.exists(labels_file):
        with open(labels_file, 'r') as f:
            labels = [int(line.strip()) for line in f.readlines()]
    else:
        num_files = len([f for f in os.listdir(args.data_dir) 
                       if f.endswith(('.tif', '.tiff', '.jp2', '.npy'))])
        labels = [i % args.num_classes for i in range(num_files)]
    
    # Créer le DataLoader de test
    # Pour l'évaluation, on utilise tout le dataset comme test
    test_dataset = Sentinel2Dataset(
        data_dir=args.data_dir,
        labels=labels,
        transform=None,
        patch_size=64
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Données de test : {len(test_dataset)} échantillons")
    
    # Noms des classes
    if args.num_classes == 10:
        # Classes EuroSAT
        class_names = [
            'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
            'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
            'River', 'SeaLake'
        ]
    else:
        class_names = [f'Classe_{i}' for i in range(args.num_classes)]
    
    # Évaluer le modèle
    results = evaluate_model(model, test_loader, device, class_names=class_names)
    
    # Afficher les résultats
    print_evaluation_results(results)
    
    # Sauvegarder les résultats
    save_evaluation_results(results, output_dir=args.output_dir)
    
    # Si l'historique d'entraînement existe, le visualiser
    history_path = os.path.join(args.output_dir, 'training_history.json')
    if os.path.exists(history_path):
        import json
        with open(history_path, 'r') as f:
            history = json.load(f)
        plot_path = os.path.join(args.output_dir, 'training_history.png')
        plot_training_history(history, save_path=plot_path)
        print(f"\nHistorique d'entraînement sauvegardé dans {plot_path}")


if __name__ == '__main__':
    main()

