# 🛰️ Classification d'Images Satellite par CNN

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Projet de classification d'images satellite Sentinel-2 utilisant des réseaux de neurones convolutifs (CNN) avancés avec le dataset EuroSAT.

## ✨ Fonctionnalités

- 🏗️ **Architectures CNN avancées** : Modèle de base + ResNet-like avec blocs résiduels et Squeeze-and-Excitation
- 🚀 **Entraînement optimisé** : Early stopping, gradient clipping, mixed precision (AMP), schedulers avancés
- 📊 **Augmentation de données** : ColorJitter, RandomErasing, flips, rotations
- 📈 **TensorBoard** : Monitoring en temps réel des métriques d'entraînement
- 🔄 **Checkpointing** : Sauvegarde et reprise de l'entraînement
- 🌐 **Interface Streamlit** : Prédiction interactive avec batch processing
- ✅ **Tests unitaires** : Couverture complète avec pytest

## 📁 Structure du projet

```
projetCNN/
├── data/                        # Données Sentinel-2 et EuroSAT
│   ├── eurosat/                # Dataset EuroSAT (téléchargé automatiquement)
│   ├── raw/                    # Images brutes
│   └── processed/              # Images préprocessées
├── models/                      # Modèles sauvegardés
│   ├── best_model.pth         # Meilleur modèle (validation)
│   └── last_checkpoint.pth    # Dernier checkpoint
├── results/                     # Résultats et visualisations
├── logs/                        # Logs TensorBoard
├── tests/                       # Tests unitaires
│   ├── test_model.py          # Tests du modèle
│   └── test_data.py           # Tests des données
├── src/
│   ├── config.py              # Configuration centralisée
│   ├── data_preprocessing.py  # Préparation et augmentation des données
│   ├── model.py               # Architectures CNN (Basic + Residual)
│   ├── train.py               # Script d'entraînement classique
│   ├── trainer.py             # Trainer avancé avec toutes les fonctionnalités
│   ├── evaluate.py            # Script d'évaluation
│   └── utils.py               # Utilitaires et visualisations
├── streamlit_app.py            # Interface web interactive
├── run_eurosat.py              # Pipeline complet EuroSAT
├── requirements.txt
└── README.md
```

## 🚀 Installation

```bash
# Cloner le projet
git clone <votre-repo>
cd projetCNN

# Installer les dépendances
pip install -r requirements.txt
```

## 📖 Utilisation

### 🎯 Pipeline EuroSAT (Recommandé)

```bash
# Télécharger et entraîner automatiquement sur EuroSAT
py run_eurosat.py
```

Ce script :
1. ⬇️ Télécharge automatiquement le dataset EuroSAT (27,000 images, 10 classes)
2. 🏋️ Entraîne le modèle CNN avec les meilleures pratiques
3. 📊 Évalue et génère les métriques
4. 💾 Sauvegarde le modèle et les résultats

### 🌐 Interface Web Interactive

```bash
streamlit run streamlit_app.py
```

Fonctionnalités :
- 📷 Prédiction sur une image unique
- 📁 Prédiction par lot (batch)
- 📊 Visualisation des probabilités
- 🎨 Interface moderne et responsive

### 📈 Monitoring TensorBoard

```bash
# Lancer TensorBoard pour visualiser l'entraînement
tensorboard --logdir logs/
```

### 🧪 Tests

```bash
# Exécuter tous les tests
py -m pytest tests/ -v

# Avec couverture
py -m pytest tests/ --cov=src --cov-report=html
```

### ⚙️ Configuration

Utilisez `src/config.py` pour personnaliser :

```python
from config import Config, TrainingConfig, ModelConfig

# Configuration personnalisée
config = Config(
    model=ModelConfig(
        model_type="residual",  # "basic" ou "residual"
        num_classes=10,
        dropout_rate=0.3
    ),
    training=TrainingConfig(
        num_epochs=100,
        batch_size=64,
        learning_rate=1e-3,
        early_stopping=True,
        use_amp=True  # Mixed precision
    )
)
config.save("my_config.json")
```

## 🏗️ Architectures Disponibles

### CropClassificationCNN (Basic)
- 4 blocs convolutifs avec BatchNorm et Dropout
- Global Average Pooling
- ~500K paramètres

### ResidualCNN (Avancé)
- Blocs résiduels avec skip connections
- Squeeze-and-Excitation attention
- Meilleur pour les grands datasets
- ~2M paramètres

## 📊 Classes EuroSAT

| Classe | Description |
|--------|-------------|
| 🌾 AnnualCrop | Cultures annuelles |
| 🌲 Forest | Forêt |
| 🌿 HerbaceousVegetation | Végétation herbacée |
| 🛣️ Highway | Autoroute |
| 🏭 Industrial | Zone industrielle |
| 🐄 Pasture | Pâturage |
| 🍇 PermanentCrop | Cultures permanentes |
| 🏘️ Residential | Zone résidentielle |
| 🌊 River | Rivière |
| 🏖️ SeaLake | Mer ou lac |

## 🔧 Options CLI

```bash
# Entraînement avec options personnalisées
py src/train.py \
    --data_dir data/processed \
    --num_classes 10 \
    --epochs 100 \
    --batch_size 64 \
    --lr 0.001

# Évaluation
py src/evaluate.py \
    --model_path models/best_model.pth \
    --output_dir results
```

## 📚 Références

- [EuroSAT Dataset](https://github.com/phelber/EuroSAT)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Sentinel-2 Mission](https://sentinel.esa.int/web/sentinel/missions/sentinel-2)

## 📄 License

MIT License - voir [LICENSE](LICENSE) pour plus de détails.

