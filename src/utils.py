"""
Module d'utilitaires pour la visualisation et l'analyse

Ce module contient des fonctions pour :
- Visualiser la matrice de confusion
- Afficher l'historique d'entraînement
- Visualiser des exemples d'images
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os
import torch
from typing import Optional, List


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8)
):
    """
    Visualise la matrice de confusion
    
    La matrice de confusion montre combien d'échantillons de chaque classe
    ont été correctement classifiés et combien ont été confondus avec d'autres classes.
    
    Args:
        cm: Matrice de confusion (array numpy)
        class_names: Liste des noms des classes
        save_path: Chemin pour sauvegarder la figure (optionnel)
        figsize: Taille de la figure
    """
    plt.figure(figsize=figsize)
    
    # Normaliser la matrice pour afficher des pourcentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Créer la heatmap avec seaborn
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Pourcentage'}
    )
    
    plt.title('Matrice de confusion normalisée', fontsize=16, fontweight='bold')
    plt.ylabel('Vraie classe', fontsize=12)
    plt.xlabel('Classe prédite', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardée dans {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (15, 5)
):
    """
    Visualise l'historique d'entraînement (loss et accuracy)
    
    Cette fonction crée deux graphiques :
    1. Évolution de la perte (loss) au cours de l'entraînement
    2. Évolution de la précision (accuracy) au cours de l'entraînement
    
    Args:
        history: Dictionnaire contenant l'historique d'entraînement
        save_path: Chemin pour sauvegarder la figure (optionnel)
        figsize: Taille de la figure
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Graphique de la perte
    ax1.plot(epochs, history['train_loss'], 'b-', label='Perte d\'entraînement', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Perte de validation', linewidth=2)
    ax1.set_title('Évolution de la perte', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Époque', fontsize=12)
    ax1.set_ylabel('Perte', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Graphique de la précision
    ax2.plot(epochs, history['train_acc'], 'b-', label='Précision d\'entraînement', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Précision de validation', linewidth=2)
    ax2.set_title('Évolution de la précision', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Époque', fontsize=12)
    ax2.set_ylabel('Précision (%)', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Historique d'entraînement sauvegardé dans {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_sample_predictions(
    model,
    dataloader,
    device,
    class_names: List[str],
    num_samples: int = 8,
    save_path: Optional[str] = None
):
    """
    Visualise des exemples de prédictions du modèle
    
    Cette fonction affiche des images avec leurs vraies labels
    et les prédictions du modèle.
    
    Args:
        model: Modèle CNN entraîné
        dataloader: DataLoader contenant les données
        device: Device sur lequel effectuer les calculs
        class_names: Liste des noms des classes
        num_samples: Nombre d'exemples à afficher
        save_path: Chemin pour sauvegarder la figure (optionnel)
    """
    model.eval()
    
    # Obtenir un batch d'images
    images, labels = next(iter(dataloader))
    images = images.to(device)
    
    # Faire des prédictions
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        probs = torch.nn.functional.softmax(outputs, dim=1)
    
    # Limiter le nombre d'exemples
    num_samples = min(num_samples, len(images))
    
    # Créer la figure
    fig, axes = plt.subplots(2, num_samples // 2, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(num_samples):
        # Afficher l'image (utiliser les 3 premières bandes pour RGB)
        img = images[i].cpu().numpy()
        # Prendre les bandes 1, 2, 3 (index 0, 1, 2) pour RGB
        rgb_img = np.transpose(img[:3], (1, 2, 0))
        rgb_img = np.clip(rgb_img, 0, 1)
        
        axes[i].imshow(rgb_img)
        axes[i].axis('off')
        
        # Afficher les labels
        true_label = class_names[labels[i]]
        pred_label = class_names[predicted[i]]
        confidence = probs[i][predicted[i]].item() * 100
        
        color = 'green' if labels[i] == predicted[i] else 'red'
        axes[i].set_title(
            f'Vrai: {true_label}\nPrédit: {pred_label}\nConfiance: {confidence:.1f}%',
            fontsize=9,
            color=color
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Exemples de prédictions sauvegardés dans {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_classification_report(
    report: dict,
    class_names: List[str],
    save_path: str
):
    """
    Sauvegarde le rapport de classification dans un fichier formaté
    
    Args:
        report: Dictionnaire du rapport de classification (sklearn)
        class_names: Liste des noms des classes
        save_path: Chemin pour sauvegarder le rapport
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("RAPPORT DE CLASSIFICATION\n")
        f.write("=" * 60 + "\n\n")
        
        # Métriques par classe
        f.write(f"{'Classe':<15} {'Précision':<12} {'Rappel':<12} {'F1-score':<12} {'Support':<10}\n")
        f.write("-" * 60 + "\n")
        
        for i, class_name in enumerate(class_names):
            if str(i) in report:
                metrics = report[str(i)]
                f.write(f"{class_name:<15} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                       f"{metrics['f1-score']:<12.4f} {int(metrics['support']):<10}\n")
        
        # Métriques globales
        f.write("-" * 60 + "\n")
        if 'macro avg' in report:
            macro = report['macro avg']
            f.write(f"{'Moyenne macro':<15} {macro['precision']:<12.4f} {macro['recall']:<12.4f} "
                   f"{macro['f1-score']:<12.4f} {int(macro['support']):<10}\n")
        
        if 'weighted avg' in report:
            weighted = report['weighted avg']
            f.write(f"{'Moyenne pondérée':<15} {weighted['precision']:<12.4f} {weighted['recall']:<12.4f} "
                   f"{weighted['f1-score']:<12.4f} {int(weighted['support']):<10}\n")
    
    print(f"Rapport de classification sauvegardé dans {save_path}")

