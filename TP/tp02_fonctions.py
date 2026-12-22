"""TP N°2 - Amélioration de la qualité de l'image 
Quatre opérations de base, chacune dans une fonction qui prend le NOM de l'image
(chaîne de caractères) et renvoie le(s) résultat(s) attendu(s)."""
import numpy as np
from PIL import Image


# ---------------------------------------------------------------- lecture
def lire_pgm(nom):
    """Lecture d'un fichier PGM (P5 binaire ou P2 ASCII) sans bibliothèque d'image."""
    with open(nom, "rb") as f:
        data = f.read()
    # --- en-tête : magic, largeur, hauteur, maxval (commentaires '#' ignorés)
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":                       
            while data[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    i += 1                                              
    dtype = np.uint8 if maxval < 256 else ">u2"
    if magic == b"P5":
        img = np.frombuffer(data, dtype=dtype, count=w * h, offset=i)
    elif magic == b"P2":
        img = np.array(data[i:].split(), dtype=np.int64)[: w * h]
    else:
        raise ValueError("Format PGM non supporté : %r" % magic)
    return img.reshape(h, w).astype(np.uint8 if maxval < 256 else np.uint16), maxval + 1


def lire_image(nom):
    """Lit un .pgm (lecteur ci-dessus) ou un .tif/.png... (via Pillow).
    Renvoie (tableau, L) où L = nombre de niveaux de gris."""
    if nom.lower().endswith(".pgm"):
        return lire_pgm(nom)
    return np.array(Image.open(nom)), 256


# ------------------------------------------------------- 1) négatif
def negatif(nom):
    """g(x,y) = L - 1 - f(x,y)"""
    f, L = lire_image(nom)
    g = (L - 1) - f.astype(np.int32)
    return g.astype(f.dtype)


# ------------------------------------- 2) paramètres statistiques couleur
def parametres_statistiques(nom):
    """Moyenne, écart-type, médiane de chaque bande (R, V, B) d'une image couleur.
    Renvoie un dictionnaire {bande: (moyenne, ecart_type, mediane)}."""
    f, _ = lire_image(nom)
    if f.ndim == 2:                                     
        f = f[:, :, None]
    f = f[:, :, :3].astype(np.float64)
    M, N, K = f.shape
    noms = ["Rouge", "Vert", "Bleu"][:K] if K == 3 else ["Gris"]
    res = {}
    for k in range(K):
        bande = f[:, :, k]
        mu = bande.sum() / (M * N)                                   # moyenne
        sigma = np.sqrt(((bande - mu) ** 2).sum() / (M * N))         # écart-type
        v = np.sort(bande.ravel())                                   # médiane
        n = v.size
        med = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
        res[noms[k]] = (mu, sigma, med)
    return res


# ------------------------- 3) changement de dynamique linéaire
def dynamique_lineaire(nom):
    """g = 255/(max-min) * (f - min) : étalement de l'histogramme sur [0, 255]."""
    f, _ = lire_image(nom)
    mn, mx = int(f.min()), int(f.max())
    if mx == mn:                                        # image constante
        return f.copy()
    g = 255.0 / (mx - mn) * (f.astype(np.float64) - mn)
    return np.round(g).astype(np.uint8)


# ------------------------------- 4) égalisation d'histogramme
def egalisation_histogramme(nom):
    """Égalisation d'histogramme : g = T(f) avec T = fonction de répartition normalisée."""
    f, L = lire_image(nom)
    M, N = f.shape
    hist = np.bincount(f.ravel(), minlength=L)          # histogramme h(i)
    cdf = np.cumsum(hist)                               # histogramme cumulé
    cdf_min = cdf[cdf > 0][0]
    T = np.round((cdf - cdf_min) / (M * N - cdf_min) * (L - 1))   # table de transformation
    T = np.clip(T, 0, L - 1).astype(np.uint8)
    return T[f], T
