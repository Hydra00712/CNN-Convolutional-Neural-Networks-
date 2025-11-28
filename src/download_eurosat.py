"""
Script pour télécharger et préparer le dataset EuroSAT

EuroSAT est un dataset de classification d'utilisation des terres
à partir d'images Sentinel-2 avec 27,000 images et 10 classes.

Référence: https://github.com/phelber/EuroSAT
"""

import os
import urllib.request
import zipfile
import shutil
from pathlib import Path
import tqdm


def download_file(url: str, destination: str, description: str = "Downloading"):
    """
    Télécharge un fichier avec une barre de progression
    
    Args:
        url: URL du fichier à télécharger
        destination: Chemin de destination
        description: Description pour la barre de progression
    """
    def progress_hook(count, block_size, total_size):
        if total_size > 0:
            percent = int(count * block_size * 100 / total_size)
            print(f"\r{description}: {percent}%", end='', flush=True)
    
    print(f"\n{description} depuis {url}...")
    urllib.request.urlretrieve(url, destination, reporthook=progress_hook)
    print(f"\n{description} terminé !")


def download_eurosat(
    output_dir: str = "data/eurosat",
    version: str = "rgb"  # "rgb" ou "ms" (multispectral)
):
    """
    Télécharge et extrait le dataset EuroSAT
    
    Le dataset EuroSAT contient :
    - 27,000 images Sentinel-2
    - 10 classes : AnnualCrop, Forest, HerbaceousVegetation, Highway, 
                   Industrial, Pasture, PermanentCrop, Residential, 
                   River, SeaLake
    - Format : 64x64 pixels
    
    Args:
        output_dir: Dossier de destination
        version: "rgb" pour RGB (3 canaux) ou "ms" pour multispectral (13 canaux)
    """
    # URLs du dataset EuroSAT (Zenodo)
    # Note: Ces URLs peuvent changer, vérifiez https://github.com/phelber/EuroSAT
    urls = {
        "rgb": "https://zenodo.org/record/7711810/files/EuroSAT_RGB.zip",
        "ms": "https://zenodo.org/record/7711810/files/EuroSAT_MS.zip"
    }
    
    if version not in urls:
        raise ValueError(f"Version doit être 'rgb' ou 'ms', reçu: {version}")
    
    url = urls[version]
    
    # Créer le dossier de destination
    os.makedirs(output_dir, exist_ok=True)
    
    # Chemin du fichier zip
    zip_path = os.path.join(output_dir, f"EuroSAT_{version.upper()}.zip")
    
    # Télécharger si pas déjà présent
    if not os.path.exists(zip_path):
        try:
            download_file(url, zip_path, f"Téléchargement EuroSAT {version.upper()}")
        except Exception as e:
            print(f"\nErreur lors du téléchargement: {e}")
            print("\nAlternative: Téléchargez manuellement depuis:")
            print("  - RGB: https://zenodo.org/record/7711810/files/EuroSAT_RGB.zip")
            print("  - MS: https://zenodo.org/record/7711810/files/EuroSAT_MS.zip")
            print(f"\nPlacez le fichier dans: {zip_path}")
            return None
    else:
        print(f"Fichier {zip_path} existe déjà, utilisation du fichier local.")
    
    # Extraire le zip
    extract_dir = os.path.join(output_dir, "extracted")
    if os.path.exists(extract_dir):
        print(f"Dossier {extract_dir} existe déjà.")
        return extract_dir
    
    print(f"\nExtraction de {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
            print("Extraction terminée !")
        
        # Trouver le dossier extrait
        extracted_folders = [f for f in os.listdir(output_dir) 
                           if os.path.isdir(os.path.join(output_dir, f)) 
                           and f != "extracted" and not f.endswith(".zip")]
        
        if extracted_folders:
            # Renommer le dossier principal
            main_folder = os.path.join(output_dir, extracted_folders[0])
            if os.path.exists(main_folder):
                # Le dataset devrait contenir un dossier avec les classes
                return main_folder
    except Exception as e:
        print(f"Erreur lors de l'extraction: {e}")
        return None
    
    return extract_dir


def prepare_eurosat_labels(data_dir: str, output_file: str = "labels.txt"):
    """
    Prépare le fichier de labels pour EuroSAT
    
    EuroSAT a 10 classes organisées en dossiers :
    - AnnualCrop
    - Forest
    - HerbaceousVegetation
    - Highway
    - Industrial
    - Pasture
    - PermanentCrop
    - Residential
    - River
    - SeaLake
    
    Args:
        data_dir: Dossier contenant les sous-dossiers de classes
        output_file: Fichier de sortie pour les labels
    """
    # Mapping des noms de classes vers indices
    class_names = [
        "AnnualCrop",           # 0
        "Forest",               # 1
        "HerbaceousVegetation", # 2
        "Highway",              # 3
        "Industrial",           # 4
        "Pasture",              # 5
        "PermanentCrop",        # 6
        "Residential",          # 7
        "River",                # 8
        "SeaLake"               # 9
    ]
    
    labels = []
    image_files = []
    
    # Parcourir chaque dossier de classe
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"Attention: Dossier {class_dir} non trouvé")
            continue
        
        # Lister les images dans ce dossier
        images = [f for f in os.listdir(class_dir) 
                 if f.endswith(('.jpg', '.jpeg', '.tif', '.tiff', '.png'))]
        
        # Ajouter les labels et fichiers
        for img in images:
            labels.append(class_idx)
            # Stocker le chemin relatif depuis data_dir
            image_files.append(os.path.join(class_name, img))
    
    # Sauvegarder les labels
    labels_path = os.path.join(data_dir, output_file)
    with open(labels_path, 'w') as f:
        for label in labels:
            f.write(f"{label}\n")
    
    # Sauvegarder le mapping des classes
    mapping_path = os.path.join(data_dir, "class_mapping.txt")
    with open(mapping_path, 'w', encoding='utf-8') as f:
        for idx, name in enumerate(class_names):
            f.write(f"{idx}: {name}\n")
    
    print(f"\nLabels préparés:")
    print(f"  - {len(labels)} images trouvées")
    print(f"  - {len(class_names)} classes")
    print(f"  - Labels sauvegardés dans: {labels_path}")
    print(f"  - Mapping sauvegardé dans: {mapping_path}")
    
    return labels, class_names


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Télécharger le dataset EuroSAT')
    parser.add_argument('--output_dir', type=str, default='data/eurosat',
                       help='Dossier de destination')
    parser.add_argument('--version', type=str, default='rgb', choices=['rgb', 'ms'],
                       help='Version du dataset (rgb ou ms)')
    parser.add_argument('--prepare_labels', action='store_true',
                       help='Préparer le fichier de labels après téléchargement')
    
    args = parser.parse_args()
    
    # Télécharger le dataset
    data_dir = download_eurosat(args.output_dir, args.version)
    
    if data_dir and args.prepare_labels:
        # Préparer les labels
        prepare_eurosat_labels(data_dir)

