"""Agrège les résultats et produit tableaux + figures + analyses (robustesse, échecs, Grad-CAM).
Usage : python -m src.evaluate
Le modèle CNN principal (checkpoints/cnn_main.pt) = meilleur macro-F1 de VALIDATION parmi les
CNN entraînés sur 100 % des données (avec / sans augmentation).
"""
import glob, os, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from sklearn.metrics import confusion_matrix, f1_score
from .utils import load_config, load_json, save_json, scores, CLASSES
from .datasets import get_splits
from .models import SmallCNN
from .classical_baseline import extract_one, ClassicalModel  # noqa
from .gradcam import grad_cam

cfg = load_config(); OUT = cfg["out_dir"]; FIG = os.path.join(OUT, "figures"); MET = os.path.join(OUT, "metrics")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def load_cnn(name):
    ck = torch.load(os.path.join(OUT, "checkpoints", name + ".pt"), weights_only=False)
    m = SmallCNN(ck["width"], ck["depth"], ck["dropout"], ck["batchnorm"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def cnn_predict(m, X):
    with torch.no_grad():
        return torch.cat([m(torch.from_numpy(np.ascontiguousarray(X[i:i + 1000])).float().div(255).unsqueeze(1)) for i in range(0, len(X), 1000)]).argmax(1).numpy()


def table():
    rows = []
    for f in sorted(glob.glob(os.path.join(MET, "classical_f*.json"))):
        r = load_json(f); rows.append({"run": os.path.basename(f)[:-5], "methode": "HOG+LBP+SVM", "fraction": r["fraction"], "augmentation": "-",
            "val_macro_f1": r["val_macro_f1"], "test_accuracy": r["test_accuracy"], "test_macro_f1": r["test_macro_f1"],
            "train_time_s": r["train_time_s"], "latency_ms": r["latency_ms"], "params_ou_sv": r["n_support_vectors"], "size_mb": r.get("size_mb")})
    for f in sorted(glob.glob(os.path.join(MET, "cnn_f*.json")) + glob.glob(os.path.join(MET, "abl_*.json"))):
        r = load_json(f); rows.append({"run": r["name"], "methode": "CNN" if r["name"].startswith("cnn") else "CNN (ablation)", "fraction": r["fraction"],
            "augmentation": "oui" if r["augment"] else "non", "val_macro_f1": r["best_val_macro_f1"], "test_accuracy": r["test_accuracy"],
            "test_macro_f1": r["test_macro_f1"], "train_time_s": r["train_time_s"], "latency_ms": r["latency_ms"], "params_ou_sv": r["n_params"], "size_mb": r["size_mb"]})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(MET, "results.csv"), index=False)
    df.to_json(os.path.join(MET, "results.json"), orient="records", indent=2, force_ascii=False)
    return df


def learning_curve(df):
    plt.figure(figsize=(5.2, 3.6))
    for lab, sel, st in [("HOG+LBP+SVM", df.run.str.startswith("classical"), "o-"),
                         ("CNN sans augmentation", df.run.str.match(r"cnn_f\d+_noaug"), "s-"), ("CNN avec augmentation", df.run.str.match(r"cnn_f\d+_aug"), "^--")]:
        d = df[sel].sort_values("fraction"); plt.plot(d.fraction * 100, d.test_macro_f1 * 100, st, label=lab)
    plt.xlabel("% des données d'apprentissage"); plt.ylabel("macro-F1 test (%)"); plt.xscale("log"); plt.xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    plt.grid(alpha=.3); plt.legend(); plt.title("Effet de la quantité de données"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "courbe_donnees.png")); plt.close()


def confusions(yte, p_cl, p_cnn):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for a, (t, p) in zip(ax, [("HOG+LBP+SVM", p_cl), ("CNN", p_cnn)]):
        cm = confusion_matrix(yte, p); a.imshow(cm, cmap="Blues"); a.set_title(f"{t} (test, 100 %)")
        a.set_xticks(range(10)); a.set_yticks(range(10)); a.set_xticklabels(CLASSES, rotation=60, ha="right"); a.set_yticklabels(CLASSES)
        for i in range(10):
            for j in range(10):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xlabel("prédit"); a.set_ylabel("réel")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "matrices_confusion.png")); plt.close()
    pairs = {}
    for name, p in [("classical", p_cl), ("cnn", p_cnn)]:
        cm = confusion_matrix(yte, p); np.fill_diagonal(cm, 0)
        top = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:5], cm.shape))[0]
        pairs[name] = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i, j in top]
    f1c, f1n = f1_score(yte, p_cl, average=None), f1_score(yte, p_cnn, average=None)
    x = np.arange(10); plt.figure(figsize=(8, 3.6)); plt.bar(x - .2, f1c * 100, .4, label="HOG+LBP+SVM"); plt.bar(x + .2, f1n * 100, .4, label="CNN")
    plt.xticks(x, CLASSES, rotation=45, ha="right"); plt.ylabel("F1 (%)"); plt.ylim(60, 100); plt.legend(); plt.title("F1 par classe (test)"); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "f1_par_classe.png")); plt.close()
    return pairs, {"classical": f1c.tolist(), "cnn": f1n.tolist()}


def curves():
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for n, l in [("cnn_f100_noaug", "sans augmentation"), ("cnn_f100_aug", "avec augmentation")]:
        h = load_json(os.path.join(MET, n + ".json"))["history"]
        ax[0].plot([e["train_loss"] for e in h], label=l); ax[1].plot([e["val_macro_f1"] for e in h], label=l)
    ax[0].set_title("Perte d'apprentissage"); ax[1].set_title("macro-F1 validation"); ax[0].set_xlabel("époque"); ax[1].set_xlabel("époque")
    ax[0].legend(); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(FIG, "courbes_apprentissage.png")); plt.close()


def filters(m):
    w = m.features[0].weight.detach().numpy()[:, 0]
    fig, ax = plt.subplots(2, 8, figsize=(8, 2.3))
    for a, k in zip(ax.ravel(), w): a.imshow(k, cmap="RdBu"); a.axis("off")
    plt.suptitle("16 filtres 3×3 de la première couche du CNN"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "filtres_couche1.png")); plt.close()


def gradcams(m, Xte, yte, p_cnn, p_cl):
    rng = np.random.RandomState(0)
    ok = [int(rng.choice(np.where((yte == c) & (p_cnn == c))[0])) for c in [0, 2, 5, 7]]
    ko = np.where(p_cnn != yte)[0]
    with torch.no_grad():
        conf = torch.cat([torch.softmax(m(torch.from_numpy(Xte[i:i + 1000]).float().div(255).unsqueeze(1)), 1) for i in range(0, len(Xte), 1000)]).max(1).values.numpy()
    ko = ko[np.argsort(-conf[ko])][:8]                       # les erreurs les plus « sûres d'elles »
    def draw(ids, title, fn):
        fig, ax = plt.subplots(2, len(ids), figsize=(1.6 * len(ids), 3.5))
        for k, i in enumerate(ids):
            cam, c, pr = grad_cam(m, torch.from_numpy(Xte[i]).float().div(255)[None, None])
            ax[0, k].imshow(Xte[i], cmap="gray"); ax[0, k].set_title(f"réel : {CLASSES[yte[i]]}\nCNN : {CLASSES[c]} ({pr[c]:.2f})\nSVM : {CLASSES[p_cl[i]]}", fontsize=6)
            ax[1, k].imshow(Xte[i], cmap="gray"); ax[1, k].imshow(cam, cmap="jet", alpha=.5); ax[0, k].axis("off"); ax[1, k].axis("off")
        plt.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(os.path.join(FIG, fn)); plt.close()
    draw(ok, "Grad-CAM : prédictions correctes", "gradcam_reussites.png")
    draw(ko, "Grad-CAM : erreurs du CNN les plus confiantes", "gradcam_echecs.png")
    return [{"idx": int(i), "reel": CLASSES[yte[i]], "cnn": CLASSES[p_cnn[i]], "confiance_cnn": float(conf[i]), "svm": CLASSES[p_cl[i]]} for i in ko]


def perturb(X, kind, rng):
    Xf = X.astype(np.float32) / 255
    if kind == "bruit gaussien": Xf = Xf + rng.randn(*Xf.shape) * cfg["robustness"]["gaussian_noise_std"]
    elif kind == "flou": Xf = np.stack([ndimage.gaussian_filter(x, cfg["robustness"]["blur_sigma"]) for x in Xf])
    elif kind == "rotation": Xf = np.stack([ndimage.rotate(x, cfg["robustness"]["rotation_deg"], reshape=False, order=1) for x in Xf])
    elif kind == "contraste": Xf = (Xf - Xf.mean((1, 2), keepdims=True)) * cfg["robustness"]["contrast_factor"] + Xf.mean((1, 2), keepdims=True)
    return np.clip(np.round(Xf * 255), 0, 255).astype(np.uint8)


def robustness(m, cl, Xte, yte, n=2000):
    rng = np.random.RandomState(1); X, y = Xte[:n], yte[:n]; res = []
    for kind in ["aucune", "bruit gaussien", "flou", "rotation", "contraste"]:
        Xp = X if kind == "aucune" else perturb(X, kind, rng)
        pc = cl.predict(np.stack([extract_one(x, cfg) for x in Xp])); pn = cnn_predict(m, Xp)
        res.append({"perturbation": kind, "svm_accuracy": scores(y, pc)["accuracy"], "svm_macro_f1": scores(y, pc)["macro_f1"],
                    "cnn_accuracy": scores(y, pn)["accuracy"], "cnn_macro_f1": scores(y, pn)["macro_f1"]}); print(res[-1], flush=True)
        if kind != "aucune":
            plt.imsave(os.path.join(FIG, f"_tmp_{kind.replace(' ', '_')}.png"), np.hstack(list(Xp[:6])), cmap="gray")
    d = pd.DataFrame(res); d.to_csv(os.path.join(MET, "robustesse.csv"), index=False)
    x = np.arange(len(d)); plt.figure(figsize=(6.5, 3.4)); plt.bar(x - .2, d.svm_macro_f1 * 100, .4, label="HOG+LBP+SVM"); plt.bar(x + .2, d.cnn_macro_f1 * 100, .4, label="CNN")
    plt.xticks(x, d.perturbation); plt.ylabel("macro-F1 (%)"); plt.title(f"Robustesse ({n} images de test)"); plt.legend(); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "robustesse.png")); plt.close()
    kinds = ["aucune", "bruit gaussien", "flou", "rotation", "contraste"]
    fig, ax = plt.subplots(5, 1, figsize=(5, 4.2)); rng = np.random.RandomState(1)
    for a, k in zip(ax, kinds):
        a.imshow(np.hstack(list((X[:8] if k == "aucune" else perturb(X[:8], k, rng)))), cmap="gray"); a.axis("off"); a.set_title(k, fontsize=7, loc="left")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "exemples_perturbations.png")); plt.close()
    for f in glob.glob(os.path.join(FIG, "_tmp_*")): os.remove(f)
    return res


def main():
    os.makedirs(FIG, exist_ok=True)
    Xtr, ytr, Xva, yva, Xte, yte = get_splits(cfg["data_dir"], OUT, cfg["seed"], cfg["dataset"]["val_size"])
    df = table(); print(df[["run", "val_macro_f1", "test_macro_f1"]].to_string())
    full = df[df.run.str.match(r"cnn_f100_(no)?aug")].sort_values("val_macro_f1", ascending=False).iloc[0].run
    shutil.copy(os.path.join(OUT, "checkpoints", full + ".pt"), os.path.join(OUT, "checkpoints", "cnn_main.pt")); print("CNN principal :", full)
    m = load_cnn("cnn_main"); cl = joblib.load(os.path.join(OUT, "checkpoints", "classical_model.joblib"))
    p_cl = np.load(os.path.join(MET, "classical_test_pred.npy")); p_cnn = cnn_predict(m, Xte)
    learning_curve(df); curves(); filters(m)
    pairs, f1 = confusions(yte, p_cl, p_cnn)
    fails = gradcams(m, Xte, yte, p_cnn, p_cl)
    rob = robustness(m, cl, Xte, yte)
    save_json({"cnn_principal": full, "paires_difficiles": pairs, "f1_par_classe": f1, "echecs": fails, "robustesse": rob}, os.path.join(MET, "analyse.json"))


if __name__ == "__main__":
    main()
