"""
Module d'entraînement avancé pour le CNN

Caractéristiques :
- Early stopping avec patience configurable
- Gradient clipping pour la stabilité
- Mixed precision training (AMP) pour la performance
- Logging avec TensorBoard
- Sauvegarde des checkpoints avec resume
- Schedulers de learning rate avancés
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Optional, Dict, Tuple, Callable
import os
import json
import time
from datetime import datetime
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class EarlyStopping:
    """
    Early stopping pour arrêter l'entraînement quand la validation stagne
    """
    
    def __init__(
        self, 
        patience: int = 10, 
        min_delta: float = 1e-4,
        mode: str = 'min'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class Trainer:
    """
    Classe d'entraînement avancée avec toutes les bonnes pratiques
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[object] = None,
        device: torch.device = torch.device('cpu'),
        config: Optional[object] = None,
        model_save_dir: str = "models",
        results_dir: str = "results",
        log_dir: str = "logs"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        
        self.model_save_dir = model_save_dir
        self.results_dir = results_dir
        self.log_dir = log_dir
        
        # Créer les dossiers
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Configuration par défaut
        self.use_amp = getattr(config, 'use_amp', True) if config else True
        self.gradient_clip_val = getattr(config, 'gradient_clip_val', 1.0) if config else 1.0
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp and device.type == 'cuda' else None
        
        # TensorBoard
        self.writer = None
        if TENSORBOARD_AVAILABLE:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.writer = SummaryWriter(os.path.join(log_dir, f"run_{timestamp}"))
        
        # Historique
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'lr': []
        }
        
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.start_epoch = 0
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Entraîne sur une époque"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            
            # Mixed precision forward
            if self.scaler is not None:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip_val > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                if self.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                
                self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
        
        return running_loss / len(self.train_loader), 100 * correct / total

    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, float]:
        """Évalue sur l'ensemble de validation"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]")

        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            if self.scaler is not None:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})

        return running_loss / len(self.val_loader), 100 * correct / total

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Sauvegarde un checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }

        # Sauvegarder le dernier checkpoint
        torch.save(checkpoint, os.path.join(self.model_save_dir, 'last_checkpoint.pth'))

        # Sauvegarder le meilleur modèle
        if is_best:
            torch.save(checkpoint, os.path.join(self.model_save_dir, 'best_model.pth'))

    def load_checkpoint(self, checkpoint_path: str):
        """Charge un checkpoint pour reprendre l'entraînement"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)

        print(f"[OK] Checkpoint chargé depuis l'époque {checkpoint['epoch']}")

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 15,
        resume_from: Optional[str] = None
    ) -> Dict:
        """
        Entraîne le modèle

        Args:
            num_epochs: Nombre d'époques
            early_stopping_patience: Patience pour early stopping (0 = désactivé)
            resume_from: Chemin vers un checkpoint pour reprendre

        Returns:
            Historique d'entraînement
        """
        if resume_from and os.path.exists(resume_from):
            self.load_checkpoint(resume_from)

        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max') \
                        if early_stopping_patience > 0 else None

        print(f"\n{'='*60}")
        print(f"Début de l'entraînement pour {num_epochs} époques")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {'Oui' if self.scaler else 'Non'}")
        print(f"Early Stopping: {'Oui (patience=' + str(early_stopping_patience) + ')' if early_stopping else 'Non'}")
        print(f"{'='*60}\n")

        start_time = time.time()

        for epoch in range(self.start_epoch, num_epochs):
            epoch_start = time.time()

            # Entraînement
            train_loss, train_acc = self.train_epoch(epoch)

            # Validation
            val_loss, val_acc = self.validate(epoch)

            # Scheduler step
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Historique
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)

            # TensorBoard logging
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.writer.add_scalar('LearningRate', current_lr, epoch)

            # Meilleur modèle
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch

            # Sauvegarder checkpoint
            self.save_checkpoint(epoch, is_best)

            # Affichage
            epoch_time = time.time() - epoch_start
            print(f"\nÉpoque {epoch+1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
            print(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")
            print(f"  LR: {current_lr:.2e}" + (" [BEST]" if is_best else ""))

            # Early stopping
            if early_stopping and early_stopping(val_acc):
                print(f"\n[Early Stopping] Arrêt après {epoch+1} époques")
                break

        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Entraînement terminé en {total_time/60:.1f} minutes")
        print(f"Meilleure précision: {self.best_val_acc:.2f}% (époque {self.best_epoch+1})")
        print(f"{'='*60}")

        # Sauvegarder l'historique
        with open(os.path.join(self.results_dir, 'training_history.json'), 'w') as f:
            json.dump(self.history, f, indent=2)

        if self.writer:
            self.writer.close()

        return self.history


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = 'adamw',
    lr: float = 1e-3,
    weight_decay: float = 1e-4
) -> optim.Optimizer:
    """Crée un optimiseur"""
    if optimizer_name.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay,
                        momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Optimiseur inconnu: {optimizer_name}")


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = 'cosine',
    num_epochs: int = 50,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    **kwargs
):
    """Crée un scheduler de learning rate"""
    if scheduler_name.lower() == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs - warmup_epochs, eta_min=min_lr
        )
    elif scheduler_name.lower() == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif scheduler_name.lower() == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, min_lr=min_lr
        )
    elif scheduler_name.lower() == 'onecycle':
        steps_per_epoch = kwargs.get('steps_per_epoch', 100)
        return optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=optimizer.param_groups[0]['lr'],
            epochs=num_epochs, steps_per_epoch=steps_per_epoch
        )
    else:
        return None

