"""
Module contenant l'architecture du CNN pour la classification des cultures

Ce module définit un réseau de neurones convolutif (CNN) adapté à la
classification d'images multispectrales Sentinel-2.

Architecture disponibles :
- CropClassificationCNN : Architecture de base avec 3 blocs convolutifs
- ResidualCNN : Architecture avancée avec blocs résiduels (ResNet-like)

Caractéristiques :
- Couches convolutives pour extraire les caractéristiques spatiales
- BatchNorm pour la stabilité de l'entraînement
- Dropout pour la régularisation
- Connexions résiduelles (ResidualCNN) pour un meilleur gradient flow
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block pour l'attention sur les canaux

    Permet au réseau d'apprendre l'importance relative de chaque canal.
    Référence: https://arxiv.org/abs/1709.01507
    """

    def __init__(self, channels: int, reduction: int = 16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    """
    Bloc résiduel avec connexion skip

    Permet un meilleur flux de gradient pendant l'entraînement
    et facilite l'apprentissage de représentations profondes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        use_se: bool = True,
        dropout_rate: float = 0.1
    ):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.se = SEBlock(out_channels) if use_se else nn.Identity()

        # Connexion skip (shortcut)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        out += identity
        out = F.relu(out)
        return out


class CropClassificationCNN(nn.Module):
    """
    CNN pour la classification des cultures agricoles à partir d'images Sentinel-2

    Architecture :
    1. Bloc convolutif 1 : Conv2d -> BatchNorm -> ReLU -> MaxPool
    2. Bloc convolutif 2 : Conv2d -> BatchNorm -> ReLU -> MaxPool
    3. Bloc convolutif 3 : Conv2d -> BatchNorm -> ReLU -> MaxPool
    4. Global Average Pooling + Couche fully connected

    Améliorations :
    - Dropout après chaque bloc convolutif
    - Global Average Pooling pour réduire les paramètres
    - Initialisation He pour les poids
    """

    def __init__(
        self,
        num_classes: int = 5,
        input_channels: int = 4,
        dropout_rate: float = 0.3,
        hidden_dim: int = 256
    ):
        """
        Initialise le modèle CNN

        Args:
            num_classes: Nombre de classes de cultures à classifier
            input_channels: Nombre de canaux d'entrée (3 pour RGB, 4 pour RGB+NIR)
            dropout_rate: Taux de dropout pour la régularisation
            hidden_dim: Dimension de la couche cachée FC
        """
        super(CropClassificationCNN, self).__init__()

        self.num_classes = num_classes
        self.input_channels = input_channels

        # Premier bloc convolutif
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout2d(dropout_rate * 0.5)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Deuxième bloc convolutif
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.dropout2 = nn.Dropout2d(dropout_rate * 0.7)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Troisième bloc convolutif
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.dropout3 = nn.Dropout2d(dropout_rate)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Quatrième bloc convolutif (nouveau)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.dropout4 = nn.Dropout2d(dropout_rate)

        # Global Average Pooling + classificateur
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(256, hidden_dim)
        self.dropout_fc = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        # Initialisation des poids (He initialization)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialise les poids avec la méthode He/Kaiming"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Passe avant (forward pass) du modèle

        Args:
            x: Tensor d'entrée de forme (batch_size, channels, height, width)

        Returns:
            Tensor de sortie avec les logits pour chaque classe
        """
        # Bloc 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)
        x = self.pool1(x)

        # Bloc 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout2(x)
        x = self.pool2(x)

        # Bloc 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout3(x)
        x = self.pool3(x)

        # Bloc 4
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.dropout4(x)

        # Global pooling + classifier
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)

        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extrait les features avant la couche de classification

        Utile pour le transfer learning ou la visualisation
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return x

    def get_model_summary(self) -> str:
        """Retourne un résumé de l'architecture du modèle"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        summary = f"""
        ╔══════════════════════════════════════════════════════════╗
        ║     Architecture du modèle CropClassificationCNN         ║
        ╠══════════════════════════════════════════════════════════╣
        ║  Nombre de classes : {self.num_classes:<36}║
        ║  Canaux d'entrée   : {self.input_channels:<36}║
        ╠══════════════════════════════════════════════════════════╣
        ║  Couches :                                               ║
        ║  • Conv1: {self.input_channels} -> 32 canaux (3x3) + BN + Dropout        ║
        ║  • Conv2: 32 -> 64 canaux (3x3) + BN + Dropout           ║
        ║  • Conv3: 64 -> 128 canaux (3x3) + BN + Dropout          ║
        ║  • Conv4: 128 -> 256 canaux (3x3) + BN + Dropout         ║
        ║  • GlobalAvgPool + FC(256 -> {self.num_classes})                       ║
        ╠══════════════════════════════════════════════════════════╣
        ║  Paramètres totaux     : {total_params:>12,}                   ║
        ║  Paramètres entraînables: {trainable_params:>12,}                   ║
        ╚══════════════════════════════════════════════════════════╝
        """
        return summary


class ResidualCNN(nn.Module):
    """
    CNN avec blocs résiduels pour la classification d'images satellites

    Architecture inspirée de ResNet avec :
    - Blocs résiduels pour un meilleur gradient flow
    - Squeeze-and-Excitation pour l'attention sur les canaux
    - Global Average Pooling pour la classification

    Plus performant que CropClassificationCNN pour les grands datasets.
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 3,
        base_channels: int = 64,
        num_blocks: List[int] = [2, 2, 2, 2],
        dropout_rate: float = 0.2,
        use_se: bool = True
    ):
        """
        Args:
            num_classes: Nombre de classes
            input_channels: Nombre de canaux d'entrée
            base_channels: Nombre de canaux de base (doublé à chaque stage)
            num_blocks: Nombre de blocs résiduels par stage
            dropout_rate: Taux de dropout
            use_se: Utiliser Squeeze-and-Excitation
        """
        super(ResidualCNN, self).__init__()

        self.num_classes = num_classes
        self.input_channels = input_channels

        # Stem: première couche convolutive
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, kernel_size=3,
                     stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Stages avec blocs résiduels
        channels = [base_channels, base_channels*2, base_channels*4, base_channels*8]
        self.layer1 = self._make_layer(channels[0], channels[0], num_blocks[0],
                                        stride=1, use_se=use_se, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(channels[0], channels[1], num_blocks[1],
                                        stride=2, use_se=use_se, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(channels[1], channels[2], num_blocks[2],
                                        stride=2, use_se=use_se, dropout_rate=dropout_rate)
        self.layer4 = self._make_layer(channels[2], channels[3], num_blocks[3],
                                        stride=2, use_se=use_se, dropout_rate=dropout_rate)

        # Classification head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(channels[3], num_classes)

        self._initialize_weights()

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
        use_se: bool,
        dropout_rate: float
    ) -> nn.Sequential:
        """Crée un stage avec plusieurs blocs résiduels"""
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride, use_se, dropout_rate))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1, use_se, dropout_rate))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialise les poids avec la méthode He/Kaiming"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extrait les features avant classification"""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return x

    def get_model_summary(self) -> str:
        """Retourne un résumé de l'architecture"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        summary = f"""
        ╔══════════════════════════════════════════════════════════╗
        ║           Architecture ResidualCNN (ResNet-like)         ║
        ╠══════════════════════════════════════════════════════════╣
        ║  Nombre de classes : {self.num_classes:<36}║
        ║  Canaux d'entrée   : {self.input_channels:<36}║
        ╠══════════════════════════════════════════════════════════╣
        ║  Features :                                              ║
        ║  • Blocs résiduels avec skip connections                 ║
        ║  • Squeeze-and-Excitation attention                      ║
        ║  • Global Average Pooling                                ║
        ║  • He/Kaiming weight initialization                      ║
        ╠══════════════════════════════════════════════════════════╣
        ║  Paramètres totaux     : {total_params:>12,}                   ║
        ║  Paramètres entraînables: {trainable_params:>12,}                   ║
        ╚══════════════════════════════════════════════════════════╝
        """
        return summary


def create_model(
    num_classes: int = 5,
    input_channels: int = 4,
    device: Union[str, torch.device] = 'cpu',
    model_type: str = 'basic',
    **kwargs
) -> nn.Module:
    """
    Fonction utilitaire pour créer une instance du modèle

    Args:
        num_classes: Nombre de classes
        input_channels: Nombre de canaux d'entrée
        device: Device sur lequel placer le modèle ('cpu' ou 'cuda')
        model_type: Type de modèle ('basic' ou 'residual')
        **kwargs: Arguments supplémentaires pour le modèle

    Returns:
        Instance du modèle initialisée
    """
    if model_type == 'residual':
        model = ResidualCNN(
            num_classes=num_classes,
            input_channels=input_channels,
            **kwargs
        )
    else:
        model = CropClassificationCNN(
            num_classes=num_classes,
            input_channels=input_channels,
            **kwargs
        )

    model = model.to(device)
    return model

