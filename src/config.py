"""
Configuration centralisée pour le projet CNN

Ce module centralise tous les hyperparamètres et configurations
pour faciliter l'expérimentation et la reproductibilité.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import json
import os


@dataclass
class DataConfig:
    """Configuration pour les données"""
    data_dir: str = "data/eurosat"
    patch_size: int = 64
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    num_workers: int = 0  # 0 pour Windows, 4+ pour Linux
    pin_memory: bool = True
    
    # Normalisation (ImageNet stats par défaut, à adapter pour Sentinel-2)
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    std: Tuple[float, ...] = (0.229, 0.224, 0.225)


@dataclass
class AugmentationConfig:
    """Configuration pour l'augmentation des données"""
    enabled: bool = True
    horizontal_flip: float = 0.5
    vertical_flip: float = 0.5
    rotation_degrees: int = 15
    color_jitter: bool = True
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.1
    random_erasing: float = 0.1  # Probability
    mixup_alpha: float = 0.0  # 0 = disabled, 0.2-0.4 typical
    cutmix_alpha: float = 0.0  # 0 = disabled


@dataclass 
class ModelConfig:
    """Configuration pour le modèle"""
    model_type: str = "basic"  # "basic" ou "residual"
    num_classes: int = 10
    input_channels: int = 3
    dropout_rate: float = 0.3
    hidden_dim: int = 256
    # Pour ResidualCNN
    base_channels: int = 64
    num_blocks: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    use_se: bool = True


@dataclass
class TrainingConfig:
    """Configuration pour l'entraînement"""
    num_epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adam", "adamw", "sgd"
    scheduler: str = "cosine"  # "step", "cosine", "plateau", "onecycle"
    
    # Learning rate scheduler params
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # Early stopping
    early_stopping: bool = True
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 1e-4
    
    # Gradient clipping
    gradient_clip_val: float = 1.0
    
    # Mixed precision training
    use_amp: bool = True  # Automatic Mixed Precision
    
    # Label smoothing
    label_smoothing: float = 0.1


@dataclass
class Config:
    """Configuration principale regroupant toutes les configs"""
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Chemins
    model_save_dir: str = "models"
    results_dir: str = "results"
    log_dir: str = "logs"
    
    # Reproductibilité
    seed: int = 42
    deterministic: bool = True
    
    def save(self, path: str):
        """Sauvegarde la configuration en JSON"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self._to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str) -> 'Config':
        """Charge la configuration depuis un fichier JSON"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls._from_dict(data)
    
    def _to_dict(self) -> dict:
        """Convertit en dictionnaire"""
        return {
            'data': self.data.__dict__,
            'augmentation': self.augmentation.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'model_save_dir': self.model_save_dir,
            'results_dir': self.results_dir,
            'log_dir': self.log_dir,
            'seed': self.seed,
            'deterministic': self.deterministic
        }
    
    @classmethod
    def _from_dict(cls, data: dict) -> 'Config':
        """Crée depuis un dictionnaire"""
        config = cls()
        if 'data' in data:
            config.data = DataConfig(**data['data'])
        if 'augmentation' in data:
            config.augmentation = AugmentationConfig(**data['augmentation'])
        if 'model' in data:
            config.model = ModelConfig(**data['model'])
        if 'training' in data:
            config.training = TrainingConfig(**data['training'])
        for key in ['model_save_dir', 'results_dir', 'log_dir', 'seed', 'deterministic']:
            if key in data:
                setattr(config, key, data[key])
        return config


# Configuration par défaut pour EuroSAT
DEFAULT_EUROSAT_CONFIG = Config(
    data=DataConfig(data_dir="data/eurosat", patch_size=64),
    model=ModelConfig(num_classes=10, input_channels=3, model_type="basic"),
    training=TrainingConfig(num_epochs=50, batch_size=64, learning_rate=1e-3)
)

