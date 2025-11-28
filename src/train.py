"""
Script d'entraînement du modèle CNN pour la classification des cultures

Ce script permet d'entraîner le modèle CNN sur les images Sentinel-2.
Il gère :
- Le chargement des données
- L'entraînement avec validation
- La sauvegarde du modèle
- L'enregistrement des métriques
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import argparse
from tqdm import tqdm
import json
from datetime import datetime
from typing import Optional

from model import CropClassificationCNN, create_model
from data_preprocessing import create_data_loaders, create_synthetic_data


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """
    Entraîne le modèle sur une époque (epoch)
    
    Args:
        model: Modèle CNN à entraîner
        train_loader: DataLoader pour les données d'entraînement
        criterion: Fonction de perte
        optimizer: Optimiseur (SGD, Adam, etc.)
        device: Device sur lequel effectuer les calculs
        
    Returns:
        Loss moyenne sur l'époque
    """
    model.train()  # Mode entraînement (active dropout, batch norm, etc.)
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Barre de progression
    pbar = tqdm(train_loader, desc="Entraînement")
    
    for batch_idx, (images, labels) in enumerate(pbar):
        # Déplacer les données sur le device (GPU si disponible)
        images = images.to(device)
        labels = labels.to(device)
        
        # Remettre à zéro les gradients
        optimizer.zero_grad()
        
        # Forward pass : calculer les prédictions
        outputs = model(images)
        
        # Calculer la perte
        loss = criterion(outputs, labels)
        
        # Backward pass : calculer les gradients
        loss.backward()
        
        # Mettre à jour les poids
        optimizer.step()
        
        # Statistiques
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Mettre à jour la barre de progression
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> tuple:
    """
    Évalue le modèle sur les données de validation
    
    Args:
        model: Modèle CNN
        val_loader: DataLoader pour les données de validation
        criterion: Fonction de perte
        device: Device sur lequel effectuer les calculs
        
    Returns:
        Tuple (loss moyenne, précision)
    """
    model.eval()  # Mode évaluation (désactive dropout, etc.)
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Pas de calcul de gradients en validation (économise de la mémoire)
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistiques
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def train(
    data_dir: str,
    labels: list,
    num_classes: int = 5,
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    model_save_dir: str = "models",
    results_dir: str = "results",
    image_files: Optional[list] = None
):
    """
    Fonction principale d'entraînement
    
    Args:
        data_dir: Chemin vers les données
        labels: Liste des labels
        num_classes: Nombre de classes
        num_epochs: Nombre d'époques
        batch_size: Taille des batches
        learning_rate: Taux d'apprentissage
        model_save_dir: Dossier pour sauvegarder le modèle
        results_dir: Dossier pour sauvegarder les résultats
    """
    # Créer les dossiers si nécessaire
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # Device (GPU si disponible, sinon CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation du device : {device}")
    
    # Créer les DataLoaders
    print("Chargement des données...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=data_dir,
        labels=labels,
        batch_size=batch_size,
        patch_size=64,
        image_files=image_files  # Passer les fichiers si fournis
    )
    
    print(f"Données d'entraînement : {len(train_loader.dataset)} échantillons")
    print(f"Données de validation : {len(val_loader.dataset)} échantillons")
    print(f"Données de test : {len(test_loader.dataset)} échantillons")
    
    # Créer le modèle
    print("\nCréation du modèle...")
    # Détecter automatiquement le nombre de canaux depuis les données
    # Pour EuroSAT RGB: 3 canaux, pour multispectral: 13 canaux
    sample_batch = next(iter(train_loader))
    input_channels = sample_batch[0].shape[1]  # (batch, channels, height, width)
    print(f"Canaux détectés: {input_channels}")
    model = create_model(num_classes=num_classes, input_channels=input_channels, device=device)
    print(model.get_model_summary())
    
    # Fonction de perte et optimiseur
    criterion = nn.CrossEntropyLoss()  # Perte pour classification multi-classes
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Scheduler pour réduire le learning rate si la perte stagne
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Historique des métriques
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_model_path = os.path.join(model_save_dir, 'best_model.pth')
    
    print(f"\nDébut de l'entraînement pour {num_epochs} époques...")
    print("=" * 60)
    
    # Boucle d'entraînement
    for epoch in range(num_epochs):
        print(f"\nÉpoque {epoch + 1}/{num_epochs}")
        print("-" * 60)
        
        # Entraînement
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validation
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Mettre à jour le learning rate
        scheduler.step(val_loss)
        
        # Enregistrer les métriques
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Afficher les résultats
        print(f"\nRésultats de l'époque {epoch + 1}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Sauvegarder le meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, best_model_path)
            print(f"  [OK] Meilleur modele sauvegarde (Val Acc: {val_acc:.2f}%)")
    
    print("\n" + "=" * 60)
    print("Entraînement terminé !")
    print(f"Meilleure précision de validation : {best_val_acc:.2f}%")
    
    # Sauvegarder l'historique
    history_path = os.path.join(results_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Historique sauvegardé dans {history_path}")
    
    # Sauvegarder le modèle final
    final_model_path = os.path.join(model_save_dir, 'final_model.pth')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'history': history
    }, final_model_path)
    print(f"Modèle final sauvegardé dans {final_model_path}")
    
    return model, history


def main():
    """Point d'entrée principal du script"""
    parser = argparse.ArgumentParser(description='Entraînement du modèle CNN')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Chemin vers les données')
    parser.add_argument('--num_classes', type=int, default=5,
                       help='Nombre de classes')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Nombre d\'époques')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Taille des batches')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Taux d\'apprentissage')
    parser.add_argument('--create_synthetic', action='store_true',
                       help='Créer des données synthétiques pour tester')
    
    args = parser.parse_args()
    
    # Si demandé, créer des données synthétiques
    if args.create_synthetic:
        print("Création de données synthétiques...")
        image_files, labels = create_synthetic_data(
            output_dir=args.data_dir,
            num_samples_per_class=50,
            num_classes=args.num_classes
        )
    else:
        # Charger les labels depuis un fichier ou les définir manuellement
        # Pour cet exemple, on suppose qu'ils sont dans un fichier labels.txt
        labels_file = os.path.join(args.data_dir, 'labels.txt')
        if os.path.exists(labels_file):
            with open(labels_file, 'r') as f:
                labels = [int(line.strip()) for line in f.readlines()]
        else:
            # Par défaut, créer des labels factices
            print("Avertissement : fichier labels.txt non trouvé. Utilisation de labels factices.")
            num_files = len([f for f in os.listdir(args.data_dir) 
                           if f.endswith(('.tif', '.tiff', '.jp2', '.npy'))])
            labels = [i % args.num_classes for i in range(num_files)]
    
    # Lancer l'entraînement
    train(
        data_dir=args.data_dir,
        labels=labels,
        num_classes=args.num_classes,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )


if __name__ == '__main__':
    main()

