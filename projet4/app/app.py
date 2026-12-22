"""Démo Streamlit : on doit lancer  avec  `streamlit run app/app.py`  (sans réentraînement)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from src.inference import load_models, preprocess, predict_both, LOW_CONF
from src.datasets import get_splits
from src.utils import CLASSES

st.set_page_config(page_title="HOG+LBP vs CNN", layout="wide")
st.title("Classification de vêtements : descripteurs classiques contre CNN")
st.caption("Fashion-MNIST, 10 classes. Les deux modèles sont déjà entraînés (aucun réentraînement).")


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_test():
    _, _, _, _, Xte, yte = get_splits("data", "outputs", 42, 10000)
    return Xte, yte


cfg, cnn, classical = get_models()
src = st.radio("Source de l'image", ["Image du jeu de test", "Importer une image"], horizontal=True)
img28, truth = None, None
if src == "Image du jeu de test":
    Xte, yte = get_test()
    i = st.slider("Indice de l'image de test", 0, len(Xte) - 1, 0)
    img28, truth = Xte[i], int(yte[i])
else:
    up = st.file_uploader("Image (png/jpg) d'un vêtement ou d'une chaussure", type=["png", "jpg", "jpeg"])
    if up:
        img28 = preprocess(Image.open(up))
        st.info("L'image est réduite à 28×28 en niveaux de gris (fond inversé si clair). "
                "Les photos réelles sont très différentes de Fashion-MNIST : prudence sur les résultats.")

if img28 is not None:
    r = predict_both(img28, cfg, cnn, classical)
    c0, c1, c2, c3 = st.columns([1, 1.2, 1.2, 1])
    with c0:
        st.image(np.kron(img28, np.ones((8, 8), dtype=np.uint8)), caption="Image 28×28" + (f" — réel : {CLASSES[truth]}" if truth is not None else ""))
    for col, key, title in [(c1, "classical", "HOG + LBP + SVM"), (c2, "cnn", "CNN")]:
        with col:
            d = r[key]; st.subheader(title)
            st.metric("Prédiction", CLASSES[d["pred"]], f"confiance {d['conf']:.0%}")
            st.write(f"Temps de calcul : {d['ms']:.1f} ms")
            if d["conf"] < LOW_CONF:
                st.warning("Confiance faible : prédiction peu fiable.")
            top = np.argsort(-d["probs"])[:3]
            st.write("Top 3 : " + ", ".join(f"{CLASSES[k]} ({d['probs'][k]:.0%})" for k in top))
    with c3:
        fig, ax = plt.subplots(figsize=(2.6, 2.6)); ax.imshow(img28, cmap="gray"); ax.imshow(r["cam"], cmap="jet", alpha=.5); ax.axis("off")
        st.pyplot(fig); st.caption("Grad-CAM du CNN (zones qui ont le plus compté)")
