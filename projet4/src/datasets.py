"""Chargement de Fashion-MNIST, découpage train/val/test et sous-ensembles emboîtés.

Le jeu est téléchargé depuis le dépôt GitHub officiel de Zalando Research.
Découpage : 50 000 images train / 10 000 val (stratifié, tiré des 60 000 images
d'apprentissage) et 10 000 images test officielles. Le découpage est sauvegardé.
"""
import gzip, os, urllib.request
import numpy as np
from sklearn.model_selection import train_test_split
from .utils import save_json, load_json

BASE = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = {"xtr": "train-images-idx3-ubyte.gz", "ytr": "train-labels-idx1-ubyte.gz",
         "xte": "t10k-images-idx3-ubyte.gz", "yte": "t10k-labels-idx1-ubyte.gz"}


def _download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for f in FILES.values():
        p = os.path.join(data_dir, f)
        if not os.path.exists(p):
            print("Téléchargement", f)
            urllib.request.urlretrieve(BASE + f, p)


def _read(path, image):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16 if image else 8)
    return data.reshape(-1, 28, 28) if image else data


def load_raw(data_dir="data"):
    _download(data_dir)
    j = lambda k: os.path.join(data_dir, FILES[k])
    return _read(j("xtr"), True), _read(j("ytr"), False), _read(j("xte"), True), _read(j("yte"), False)


def get_splits(data_dir="data", out_dir="outputs", seed=42, val_size=10000):
    """Retourne (Xtr, ytr, Xva, yva, Xte, yte) et sauvegarde les indices du découpage."""
    X, y, Xte, yte = load_raw(data_dir)
    path = os.path.join(out_dir, "metrics", "split.json")
    if os.path.exists(path):
        s = load_json(path)
        tr, va = np.array(s["train_idx"]), np.array(s["val_idx"])
    else:
        idx = np.arange(len(X))
        tr, va = train_test_split(idx, test_size=val_size, stratify=y, random_state=seed)
        save_json({"seed": seed, "train_idx": tr.tolist(), "val_idx": va.tolist()}, path)
    return X[tr], y[tr], X[va], y[va], Xte, yte


def nested_subset(y, fraction, seed=42):
    """Indices d'un sous-ensemble stratifié ; les sous-ensembles sont EMBOÎTÉS
    (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %) car on prend les premiers éléments d'un
    ordre aléatoire fixe, classe par classe."""
    rng = np.random.RandomState(seed)
    keep = []
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        ids = ids[rng.permutation(len(ids))]
        keep.append(ids[: int(round(fraction * len(ids)))])
    return np.sort(np.concatenate(keep))


def augment_batch(x, rng):
    """Augmentation légère pour des vêtements : miroir horizontal + translation ±2 px.
    x : tenseur (B,1,28,28) en [0,1]."""
    import torch
    B = x.shape[0]
    flip = torch.from_numpy(rng.rand(B) < 0.5)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = torch.nn.functional.pad(x, (2, 2, 2, 2))
    dx, dy = rng.randint(0, 5, B), rng.randint(0, 5, B)
    return torch.stack([xp[i, :, dy[i]:dy[i] + 28, dx[i]:dx[i] + 28] for i in range(B)])
