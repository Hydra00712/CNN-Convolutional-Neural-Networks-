"""
Interface Streamlit pour la classification d'images EuroSAT

Fonctionnalités :
- Prédiction sur une seule image
- Prédiction par lot (batch)
- Visualisation des probabilités
- Affichage des statistiques du modèle

Usage :
    streamlit run streamlit_app.py
"""

import os
import io
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

import sys
sys.path.append("src")
from model import create_model  # noqa: E402

# Configuration
CLASS_NAMES: List[str] = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

CLASS_DESCRIPTIONS: dict = {
    "AnnualCrop": "🌾 Culture annuelle (blé, maïs, etc.)",
    "Forest": "🌲 Forêt",
    "HerbaceousVegetation": "🌿 Végétation herbacée",
    "Highway": "🛣️ Autoroute",
    "Industrial": "🏭 Zone industrielle",
    "Pasture": "🐄 Pâturage",
    "PermanentCrop": "🍇 Culture permanente (vignes, vergers)",
    "Residential": "🏘️ Zone résidentielle",
    "River": "🌊 Rivière",
    "SeaLake": "🏖️ Mer ou lac",
}

MODEL_PATH = "models/best_model.pth"
IMAGE_SIZE = 64

# Normalisation EuroSAT
EUROSAT_MEAN = (0.3444, 0.3803, 0.4078)
EUROSAT_STD = (0.2027, 0.1369, 0.1156)


@st.cache_resource
def load_model(device: torch.device) -> torch.nn.Module:
    """Charge le modèle avec mise en cache"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Le modèle 'models/best_model.pth' est introuvable. "
            "Lancez d'abord 'py run_eurosat.py' pour entraîner."
        )
    model = create_model(num_classes=len(CLASS_NAMES), input_channels=3, device=device)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def preprocess_image(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    """
    Convertit une image PIL en tensor normalisé

    Args:
        image: Image PIL
        normalize: Appliquer la normalisation EuroSAT

    Returns:
        Tensor de forme (1, 3, 64, 64)
    """
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # (C, H, W)

    if normalize:
        for c in range(3):
            arr[c] = (arr[c] - EUROSAT_MEAN[c]) / EUROSAT_STD[c]

    tensor = torch.from_numpy(arr).unsqueeze(0)
    return tensor


def predict_single(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device
) -> Tuple[int, np.ndarray]:
    """Prédit la classe d'une seule image"""
    tensor = preprocess_image(image).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return pred_idx, probs


def main():
    st.set_page_config(
        page_title="🛰️ EuroSAT Classifier",
        page_icon="🛰️",
        layout="wide"
    )

    # Header
    st.title("🛰️ Classification d'Images Satellite EuroSAT")
    st.markdown("""
    Cette application utilise un **réseau de neurones convolutif (CNN)** entraîné sur le dataset
    [EuroSAT](https://github.com/phelber/EuroSAT) pour classifier des images Sentinel-2 en 10 catégories.
    """)

    # Sidebar avec infos
    with st.sidebar:
        st.header("ℹ️ À propos")
        st.markdown("""
        **EuroSAT** contient 27,000 images Sentinel-2
        avec 10 classes d'utilisation des terres.

        **Classes disponibles :**
        """)
        for name, desc in CLASS_DESCRIPTIONS.items():
            st.markdown(f"- {desc}")

        st.divider()
        st.markdown("**Device utilisé :**")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.code(f"{'🚀 GPU (CUDA)' if device.type == 'cuda' else '💻 CPU'}")

    # Charger le modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = load_model(device)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("💡 Conseil : Exécutez `py run_eurosat.py` pour entraîner le modèle.")
        st.stop()

    # Tabs pour différentes fonctionnalités
    tab1, tab2 = st.tabs(["📷 Image unique", "📁 Batch de plusieurs images"])

    with tab1:
        st.subheader("Classifier une image")
        uploaded_file = st.file_uploader(
            "Glissez-déposez une image satellite",
            type=["jpg", "jpeg", "png"],
            key="single"
        )

        if uploaded_file is not None:
            image = Image.open(io.BytesIO(uploaded_file.read()))

            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(image, caption="Image importée", use_container_width=True)

            with col2:
                with st.spinner("🔍 Analyse en cours..."):
                    pred_idx, probs = predict_single(model, image, device)

                # Résultat principal
                pred_class = CLASS_NAMES[pred_idx]
                confidence = probs[pred_idx]

                st.success(f"### {CLASS_DESCRIPTIONS[pred_class]}")
                st.metric("Confiance", f"{confidence:.1%}")

                # Top 3 prédictions
                st.markdown("**Top 3 prédictions :**")
                top3_idx = np.argsort(probs)[-3:][::-1]
                for idx in top3_idx:
                    st.progress(float(probs[idx]), text=f"{CLASS_NAMES[idx]}: {probs[idx]:.1%}")

                # Graphique
                st.markdown("**Distribution des probabilités :**")
                prob_df = pd.DataFrame({
                    "Classe": CLASS_NAMES,
                    "Probabilité": probs
                }).sort_values("Probabilité", ascending=True)
                st.bar_chart(prob_df.set_index("Classe"))
        else:
            st.info("📤 Uploadez une image pour commencer l'analyse.")

    with tab2:
        st.subheader("Classifier plusieurs images")
        uploaded_files = st.file_uploader(
            "Glissez-déposez plusieurs images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch"
        )

        if uploaded_files:
            results = []
            cols = st.columns(min(4, len(uploaded_files)))

            for i, file in enumerate(uploaded_files):
                image = Image.open(io.BytesIO(file.read()))
                pred_idx, probs = predict_single(model, image, device)

                results.append({
                    "Fichier": file.name,
                    "Classe prédite": CLASS_NAMES[pred_idx],
                    "Confiance": f"{probs[pred_idx]:.1%}"
                })

                with cols[i % len(cols)]:
                    st.image(image, caption=CLASS_NAMES[pred_idx], use_container_width=True)

            st.divider()
            st.markdown("### 📊 Résumé des prédictions")
            st.dataframe(pd.DataFrame(results), use_container_width=True)
        else:
            st.info("📤 Uploadez plusieurs images pour une analyse par lot.")


if __name__ == "__main__":
    main()

