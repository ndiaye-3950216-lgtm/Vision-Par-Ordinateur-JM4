"""Exploration des données : distribution des classes, exemples, statistiques, HOG/LBP, contrôle du découpage."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from .utils import load_config, CLASSES, save_json
from .datasets import get_splits, load_raw


def main():
    cfg = load_config(); FIG = os.path.join(cfg["out_dir"], "figures")
    os.makedirs(FIG, exist_ok=True)
    Xtr, ytr, Xva, yva, Xte, yte = get_splits(cfg["data_dir"], cfg["out_dir"], cfg["seed"], cfg["dataset"]["val_size"])
    X0, y0, _, _ = load_raw(cfg["data_dir"])
    tr = np.array(__import__("json").load(open(os.path.join(cfg["out_dir"], "metrics", "split.json")))["train_idx"])
    va = np.array(__import__("json").load(open(os.path.join(cfg["out_dir"], "metrics", "split.json")))["val_idx"])
    stats = {"n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte), "image_size": list(Xtr.shape[1:]),
             "overlap_train_val": int(len(set(tr) & set(va))),
             "images_identiques_train_test": int(len({x.tobytes() for x in Xtr} & {x.tobytes() for x in Xte})),
             "pixel_mean": float(Xtr.mean() / 255), "pixel_std": float(Xtr.std() / 255),
             "classes_train": np.bincount(ytr).tolist(), "classes_val": np.bincount(yva).tolist(), "classes_test": np.bincount(yte).tolist()}
    save_json(stats, os.path.join(cfg["out_dir"], "metrics", "exploration.json")); print(stats)
    fig, ax = plt.subplots(3, 10, figsize=(11, 3.6))
    for c in range(10):
        ids = np.where(ytr == c)[0][:3]
        for r, i in enumerate(ids):
            ax[r, c].imshow(Xtr[i], cmap="gray"); ax[r, c].axis("off")
        ax[0, c].set_title(CLASSES[c], fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "exemples_classes.png"), dpi=130); plt.close()
    plt.figure(figsize=(6, 3)); x = np.arange(10)
    plt.bar(x - .27, stats["classes_train"], .27, label="train"); plt.bar(x, stats["classes_val"], .27, label="val"); plt.bar(x + .27, stats["classes_test"], .27, label="test")
    plt.xticks(x, CLASSES, rotation=45, ha="right"); plt.legend(); plt.title("Effectif par classe (classes équilibrées)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "distribution_classes.png"), dpi=130); plt.close()
    img = Xtr[np.where(ytr == 6)[0][0]]
    _, hi = hog(img, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2), visualize=True)
    lbp = local_binary_pattern(img, 8, 1, "uniform")
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.6))
    for a, (im, t) in zip(ax, [(img, "image (Chemise)"), (hi, "HOG : orientations des gradients"), (lbp, "LBP : micro-textures")]):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=8); a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "hog_lbp.png"), dpi=130); plt.close()


if __name__ == "__main__":
    main()
