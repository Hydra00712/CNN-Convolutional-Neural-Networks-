"""
Tests unitaires pour le prétraitement des données

Exécuter avec : pytest tests/ -v
"""

import pytest
import torch
import numpy as np
import tempfile
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import (
    AdvancedAugmentation, Normalize, Sentinel2Dataset,
    create_synthetic_data, EUROSAT_MEAN, EUROSAT_STD
)


class TestAdvancedAugmentation:
    """Tests pour les augmentations"""
    
    def test_augmentation_creation(self):
        """Test la création d'un augmenteur"""
        aug = AdvancedAugmentation()
        assert aug is not None
    
    def test_augmentation_output_shape(self):
        """Test que la forme de sortie est préservée"""
        aug = AdvancedAugmentation(normalize=False)
        x = torch.rand(3, 64, 64)
        output = aug(x)
        assert output.shape == x.shape
    
    def test_augmentation_with_normalization(self):
        """Test l'augmentation avec normalisation"""
        aug = AdvancedAugmentation(normalize=True)
        x = torch.rand(3, 64, 64)
        output = aug(x)
        
        # Les valeurs normalisées peuvent être négatives
        assert output.shape == x.shape
    
    def test_augmentation_reproducibility_with_seed(self):
        """Test que les augmentations sont reproductibles avec seed"""
        aug = AdvancedAugmentation(
            horizontal_flip=1.0,  # Toujours flip
            vertical_flip=0.0,
            rotation=False,
            color_jitter=False,
            normalize=False
        )
        
        torch.manual_seed(42)
        x = torch.rand(3, 64, 64)
        
        # Avec flip=1.0, le résultat devrait être flippé
        output = aug(x.clone())
        expected = torch.flip(x, [2])
        
        assert torch.allclose(output, expected)


class TestNormalize:
    """Tests pour la normalisation"""
    
    def test_normalize_creation(self):
        """Test la création d'un normaliseur"""
        norm = Normalize()
        assert norm is not None
    
    def test_normalize_output_shape(self):
        """Test que la forme est préservée"""
        norm = Normalize()
        x = torch.rand(3, 64, 64)
        output = norm(x)
        assert output.shape == x.shape
    
    def test_normalize_values(self):
        """Test que la normalisation est correcte"""
        norm = Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        x = torch.ones(3, 64, 64)  # Tous à 1
        output = norm(x)
        
        # (1 - 0.5) / 0.5 = 1
        expected = torch.ones(3, 64, 64)
        assert torch.allclose(output, expected)


class TestSentinel2Dataset:
    """Tests pour le dataset"""
    
    @pytest.fixture
    def temp_dataset(self):
        """Crée un dataset temporaire pour les tests"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Créer quelques images synthétiques
            for i in range(10):
                img = np.random.rand(3, 64, 64).astype(np.float32)
                np.save(os.path.join(tmpdir, f"img_{i:03d}.npy"), img)
            
            labels = [i % 3 for i in range(10)]
            yield tmpdir, labels
    
    def test_dataset_length(self, temp_dataset):
        """Test la longueur du dataset"""
        tmpdir, labels = temp_dataset
        dataset = Sentinel2Dataset(tmpdir, labels, patch_size=64)
        assert len(dataset) == 10
    
    def test_dataset_getitem(self, temp_dataset):
        """Test l'accès à un élément"""
        tmpdir, labels = temp_dataset
        dataset = Sentinel2Dataset(tmpdir, labels, patch_size=64)
        
        image, label = dataset[0]
        
        assert isinstance(image, torch.Tensor)
        assert isinstance(label, int)
        assert label == labels[0]
    
    def test_dataset_with_transform(self, temp_dataset):
        """Test avec une transformation"""
        tmpdir, labels = temp_dataset
        transform = Normalize()
        dataset = Sentinel2Dataset(tmpdir, labels, transform=transform, patch_size=64)
        
        image, label = dataset[0]
        assert isinstance(image, torch.Tensor)


class TestSyntheticData:
    """Tests pour la génération de données synthétiques"""
    
    def test_create_synthetic_data(self):
        """Test la création de données synthétiques"""
        with tempfile.TemporaryDirectory() as tmpdir:
            files, labels = create_synthetic_data(
                output_dir=tmpdir,
                num_samples_per_class=5,
                num_classes=3,
                patch_size=64
            )
            
            assert len(files) == 15  # 5 * 3
            assert len(labels) == 15
            assert set(labels) == {0, 1, 2}
    
    def test_synthetic_data_shapes(self):
        """Test les formes des données synthétiques"""
        with tempfile.TemporaryDirectory() as tmpdir:
            files, labels = create_synthetic_data(
                output_dir=tmpdir,
                num_samples_per_class=2,
                num_classes=2,
                patch_size=32
            )
            
            # Vérifier la première image
            img = np.load(os.path.join(tmpdir, files[0]))
            assert img.shape == (4, 32, 32)

