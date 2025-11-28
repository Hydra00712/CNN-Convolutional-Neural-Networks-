"""
Tests unitaires pour le modèle CNN

Exécuter avec : pytest tests/ -v
"""

import pytest
import torch
import numpy as np
import sys
import os

# Ajouter le dossier src au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import CropClassificationCNN, ResidualCNN, create_model, SEBlock, ResidualBlock


class TestCropClassificationCNN:
    """Tests pour l'architecture de base"""
    
    def test_model_creation(self):
        """Test la création du modèle"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        assert model is not None
        assert model.num_classes == 10
        assert model.input_channels == 3
    
    def test_forward_pass(self):
        """Test la passe avant avec un batch de données"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        model.eval()
        
        # Créer un batch de données aléatoires
        batch_size = 4
        x = torch.randn(batch_size, 3, 64, 64)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, 10)
    
    def test_different_input_channels(self):
        """Test avec différents nombres de canaux d'entrée"""
        for channels in [1, 3, 4, 13]:
            model = CropClassificationCNN(num_classes=5, input_channels=channels)
            x = torch.randn(2, channels, 64, 64)
            
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (2, 5)
    
    def test_different_image_sizes(self):
        """Test avec différentes tailles d'images (doit fonctionner grâce au GlobalAvgPool)"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        
        for size in [32, 64, 128]:
            x = torch.randn(2, 3, size, size)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (2, 10)
    
    def test_get_features(self):
        """Test l'extraction de features"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        x = torch.randn(2, 3, 64, 64)
        
        with torch.no_grad():
            features = model.get_features(x)
        
        assert features.shape == (2, 256)  # 256 est hidden_dim par défaut
    
    def test_parameter_count(self):
        """Test que le modèle a des paramètres"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params == total_params  # Tous les params devraient être entraînables


class TestResidualCNN:
    """Tests pour l'architecture résiduelle"""
    
    def test_model_creation(self):
        """Test la création du modèle résiduel"""
        model = ResidualCNN(num_classes=10, input_channels=3)
        assert model is not None
    
    def test_forward_pass(self):
        """Test la passe avant"""
        model = ResidualCNN(num_classes=10, input_channels=3)
        model.eval()
        
        x = torch.randn(4, 3, 64, 64)
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (4, 10)
    
    def test_residual_block(self):
        """Test le bloc résiduel isolé"""
        block = ResidualBlock(64, 128, stride=2)
        x = torch.randn(2, 64, 32, 32)
        
        output = block(x)
        assert output.shape == (2, 128, 16, 16)
    
    def test_se_block(self):
        """Test le bloc Squeeze-and-Excitation"""
        se = SEBlock(64, reduction=16)
        x = torch.randn(2, 64, 32, 32)
        
        output = se(x)
        assert output.shape == x.shape


class TestCreateModel:
    """Tests pour la fonction factory"""
    
    def test_create_basic_model(self):
        """Test création d'un modèle de base"""
        model = create_model(num_classes=10, input_channels=3, model_type='basic')
        assert isinstance(model, CropClassificationCNN)
    
    def test_create_residual_model(self):
        """Test création d'un modèle résiduel"""
        model = create_model(num_classes=10, input_channels=3, model_type='residual')
        assert isinstance(model, ResidualCNN)
    
    def test_device_placement(self):
        """Test le placement sur device"""
        model = create_model(num_classes=10, device='cpu')
        assert next(model.parameters()).device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA non disponible")
    def test_cuda_device(self):
        """Test le placement sur GPU si disponible"""
        model = create_model(num_classes=10, device='cuda')
        assert next(model.parameters()).device.type == 'cuda'


class TestModelGradients:
    """Tests pour les gradients"""
    
    def test_gradient_flow(self):
        """Test que les gradients circulent correctement"""
        model = CropClassificationCNN(num_classes=10, input_channels=3)
        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Vérifier que tous les paramètres ont des gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Pas de gradient pour {name}"
            assert not torch.isnan(param.grad).any(), f"NaN dans les gradients de {name}"

