# 🏭 Détection d’Anomalies Visuelles sur MVTec AD
# ===================================================
# Projet complet de détection d’anomalies industrielles à partir d’images.
# Objectif : apprendre uniquement à partir d’images normales pour identifier automatiquement les défauts visuels.

---

## 🎯 Objectif du projet
# ---------------------------------------------------
# Ce projet automatise l’inspection qualité visuelle
# dans un contexte industriel où les anomalies (rayures, fissures, taches)
# peuvent engendrer des coûts élevés.
# L’objectif est de remplacer l’inspection manuelle (lente et subjective)
# par une approche de vision par ordinateur.

# Trois approches principales ont été comparées :
1. **Autoencodeur convolutionnel (ConvAE)** : apprend à reconstruire les images normales et détecte les anomalies via l’erreur de reconstruction.
2. **Features pré-entraînées (ResNet18)** : exploite un réseau pré-entraîné sur ImageNet pour extraire des représentations visuelles et mesurer la distance à la normalité.
3. **Méthode classique** : compare chaque image test à une image moyenne calculée à partir des images normales.

# Une interface web Streamlit permet de tester et visualiser les résultats en temps réel.

---

## 🧠 Jeu de données : MVTec AD
# ---------------------------------------------------
# Dataset de référence pour la détection d’anomalies visuelles industrielles.
# Il contient 15 catégories d’objets et textures :
# bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper.

# Structure du dataset :
- `train/` : images normales (apprentissage)
- `test/` : images normales + anormales (évaluation)
- `ground_truth/` : masques binaires indiquant les zones de défauts

# Caractéristiques :
# - ~5400 images
# - Résolution : 1024×1024 pixels
# - Anomalies : fissures, rayures, déformations, contamination, etc.

# Lien officiel :
👉 [https://www.mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

## ⚙️ Installation
# ---------------------------------------------------
# Étapes pour lancer le projet localement.

# 1️⃣ Cloner le dépôt GitHub :
```bash
git clone https://github.com/antho4242/mvtec-anomaly-detection.git
cd mvtec-anomaly-detection
```

# 2️⃣ Installer les dépendances :
```bash
pip install -r requirements.txt
```

# (Optionnel) Installer Jupyter si besoin :
```bash
pip install notebook
```

---

## 🚀 Utilisation du projet
# ---------------------------------------------------
# Deux façons d’utiliser le projet :
#   🔹 via le notebook pour l’entraînement et l’analyse
#   🔹 via Streamlit pour la démonstration interactive

### 🔸 Exécution du notebook
# Lancer le fichier principal :
```bash
jupyter notebook "Code traitement.ipynb"
```
# Le notebook contient :
# - Chargement du dataset MVTec AD
# - Entraînement sur images normales
# - Évaluation sur images normales et anormales
# - Calcul des scores d’anomalie
# - Génération des heatmaps de défauts

### 🔸 Exécution de l’application Streamlit
# Lancer l’interface graphique :
```bash
streamlit run app_streamlit.py
```
# L’application permet :
# - De choisir une catégorie du dataset (bottle, capsule, etc.)
# - De sélectionner une méthode (Autoencodeur, Features, Classique)
# - D’afficher le score d’anomalie et la heatmap correspondante
# - D’observer les résultats en direct

---

## 📊 Exemple de fonctionnement
# ---------------------------------------------------
# Exemple typique d’utilisation :
# 1️⃣ Choisir la catégorie : "bottle"
# 2️⃣ Sélectionner la méthode : "Features pré-entraînées"
# 3️⃣ L’application affiche :
#    - L’image d’entrée
#    - La heatmap indiquant les zones suspectes
#    - Le score global d’anomalie
#    - Une étiquette : "Normal" ou "Anormal"

---


# Conclusion :
# La méthode "Features pré-entraînées" (ResNet18) offre le meilleur compromis entre précision et rapidité.

---

## 📂 Structure du projet
# ---------------------------------------------------
# Organisation du dépôt GitHub :

```
mvtec-anomaly-detection/
│
├── Code traitement.ipynb     # Notebook principal (apprentissage, test)
├── app.py          # Interface Streamlit (démonstration)
├── requirements.txt          # Liste des dépendances
└── README.md                 # Description complète du projet
```


---

## 👨‍💻 Auteurs
# ---------------------------------------------------
# Informations sur le projet et son encadrement :

Projet réalisé dans le cadre du **Bachelor Data Science**  
**Université Catholique de l’Ouest – 2025**  
Encadrant : *Fabien Lionti*  

Étudiants :
- **Anthony Valour**
- **Ruth Esther Malela-Fila**

---

## 📜 Licence
# ---------------------------------------------------
# Ce projet est distribué sous licence MIT.
# Il peut être librement utilisé, modifié et partagé à des fins éducatives.

---
