# app.py — Détection d'anomalies MVTec multi-catégories (version Mahalanobis)
import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.models as models
import numpy as np, json
from pathlib import Path
import matplotlib.pyplot as plt

# --- CONFIG GLOBALE ---
ART = Path("artifacts")
CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile",
    "toothbrush", "transistor", "wood", "zipper"
]

st.set_page_config(page_title="MVTec Anomaly Detection", layout="centered")
st.title("🧠 Détection d'anomalies sur le dataset MVTec")
st.caption("Basé sur ResNet18 + distance de Mahalanobis dans l’espace latent")

# --- Sélection catégorie ---
category = st.selectbox("Choisis une catégorie :", CATEGORIES)

mean_path = ART / f"{category}_mean.pt"
cov_path = ART / f"{category}_cov_inv.pt"
meta_path = ART / f"{category}_meta.json"

if not mean_path.exists() or not cov_path.exists():
    st.error(f"❌ Artefacts manquants pour '{category}' (fichiers .pt). Vérifie le dossier {ART}/")
    st.stop()

# --- Device + modèle ---
device = "cuda" if torch.cuda.is_available() else "cpu"
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-2]).to(device).eval()

# --- Charger artefacts ---
mean_vec = torch.load(mean_path, map_location=device).float()
cov_inv = torch.load(cov_path, map_location=device).float()

with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)
threshold = float(meta["threshold"])

st.write(f"**Seuil 99% (val)** : `{threshold:.4f}`")

# --- Prétraitement image ---
IM_SIZE = 256
IM_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IM_STD  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def preprocess(img_pil):
    img = img_pil.convert("RGB").resize((IM_SIZE, IM_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    t = torch.from_numpy(arr)
    t = (t - IM_MEAN) / IM_STD
    return t.unsqueeze(0).to(device)

# --- Distance Mahalanobis ---
@torch.no_grad()
def compute_mahalanobis(x):
    feats = feature_extractor(x)
    feats = feats.mean(dim=[2, 3])  # [1,512]
    diff = feats - mean_vec.to(device)
    dist = torch.sqrt((diff @ cov_inv.to(device) @ diff.T).squeeze())
    return dist.item()

# --- Heatmap (approximée par écart quadratique) ---
@torch.no_grad()
def compute_heatmap(x):
    feats = feature_extractor(x)[0]
    mean_broadcast = mean_vec[0][:, None, None].to(feats.device)
    diff = (feats - mean_broadcast) ** 2
    heat = torch.sqrt(diff.sum(dim=0, keepdim=True))
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    heat = F.interpolate(heat.unsqueeze(0), size=(IM_SIZE, IM_SIZE), mode="bilinear", align_corners=False)[0, 0]
    return heat.cpu().numpy()

# --- Interface utilisateur ---
uploaded = st.file_uploader("Charge une image à tester", type=["png", "jpg", "jpeg"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption=f"Image ({category})", use_container_width=True)

    if st.button("Analyser l’image"):
        x = preprocess(img)
        dist = compute_mahalanobis(x)
        verdict = "✅ Conforme" if dist <= threshold else "🚨 Défaut détecté"
        color = "green" if dist <= threshold else "red"

        st.markdown(f"**Distance Mahalanobis :** `{dist:.4f}`")
        st.markdown(f"<h3 style='color:{color}'>{verdict}</h3>", unsafe_allow_html=True)

        # --- Heatmap ---
        hm = compute_heatmap(x)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].imshow(np.asarray(img.resize((IM_SIZE, IM_SIZE))))
        ax[0].set_title("Image")
        ax[0].axis("off")
        ax[1].imshow(np.asarray(img.resize((IM_SIZE, IM_SIZE))))
        ax[1].imshow(hm, cmap="jet", alpha=0.5)
        ax[1].set_title("Carte d’anomalies")
        ax[1].axis("off")
        st.pyplot(fig)
