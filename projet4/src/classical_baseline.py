"""Pipeline classique : descripteurs HOG + LBP -> standardisation -> SVM (noyau RBF).

Règles respectées : la standardisation est APPRISE sur le sous-ensemble d'apprentissage
uniquement ; C est choisi sur la validation ; le test n'est utilisé qu'une fois, à la fin.
Usage :
    python -m src.classical_baseline --compare          # choix du classifieur (validation, 25 %)
    python -m src.classical_baseline --fraction 0.1     # une fraction
"""
import argparse, os, time
import numpy as np, joblib
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from .utils import load_config, set_seed, save_json, scores, Timer
from .datasets import get_splits, nested_subset


def extract_one(img, cfg):
    h, l = cfg["classical"]["hog"], cfg["classical"]["lbp"]
    f_hog = hog(img, orientations=h["orientations"],
                pixels_per_cell=(h["pixels_per_cell"],) * 2,
                cells_per_block=(h["cells_per_block"],) * 2, feature_vector=True)
    lbp = local_binary_pattern(img, l["P"], l["R"], l["method"])
    n_bins, g = l["P"] + 2, l["grid"]
    step = img.shape[0] // g
    hists = []
    for i in range(g):
        for j in range(g):
            patch = lbp[i * step:(i + 1) * step, j * step:(j + 1) * step]
            hh, _ = np.histogram(patch, bins=n_bins, range=(0, n_bins))
            hists.append(hh / hh.sum())
    return np.concatenate([f_hog, np.concatenate(hists)]).astype(np.float32)


def extract_features(X, cfg):
    return np.stack([extract_one(x, cfg) for x in X])


def cached_features(name, X, cfg):
    path = os.path.join(cfg["data_dir"], f"feat_{name}.npy")
    if os.path.exists(path):
        return np.load(path)
    F = extract_features(X, cfg)
    np.save(path, F)
    return F


class ClassicalModel:
    """Standardisation -> (PCA optionnelle) -> SVM RBF, + calibration des probabilités sur la validation."""
    def __init__(self, cfg, C=10.0, gamma="scale"):
        self.cfg, self.C, self.gamma = cfg, C, gamma

    def fit(self, F, y):
        self.scaler = StandardScaler().fit(F)
        k = self.cfg["classical"]["pca_components"]       # null -> pas de PCA
        self.pca = PCA(k, random_state=0).fit(self.scaler.transform(F)) if k else None
        self.svm = SVC(C=self.C, gamma=self.gamma, kernel="rbf", decision_function_shape="ovr")
        self.svm.fit(self._z(F), y)
        return self

    def _z(self, F):
        Z = self.scaler.transform(F)
        return self.pca.transform(Z) if self.pca is not None else Z

    def decision(self, F):
        return self.svm.decision_function(self._z(F))

    def predict(self, F):
        return self.svm.predict(self._z(F))

    def calibrate(self, Fval, yval):
        """Régression logistique sur les scores du SVM (jeu de validation) -> probabilités."""
        self.cal = LogisticRegression(max_iter=1000).fit(self.decision(Fval), yval)
        return self

    def predict_proba(self, F):
        return self.cal.predict_proba(self.decision(F))


def compare_classifiers(cfg, Ftr, ytr, Fva, yva, fraction=0.25):
    idx = nested_subset(ytr, fraction, cfg["seed"])
    sc = StandardScaler().fit(Ftr[idx])
    Z, Zv = sc.transform(Ftr[idx]), sc.transform(Fva)
    models = {
        "Régression logistique": LogisticRegression(max_iter=300),
        "SVM linéaire": LinearSVC(C=0.1, max_iter=3000),
        "k-NN (k=5)": KNeighborsClassifier(5),
        "Random Forest (200)": RandomForestClassifier(200, n_jobs=-1, random_state=0),
        "SVM RBF (C=10)": SVC(C=10, gamma="scale"),
    }
    rows = []
    for name, m in models.items():
        with Timer() as t:
            m.fit(Z, ytr[idx])
        s = scores(yva, m.predict(Zv))
        rows.append({"classifieur": name, "fraction": fraction, "split": "validation",
                     **s, "fit_s": round(t.elapsed, 1)})
        print(rows[-1], flush=True)
    save_json(rows, os.path.join(cfg["out_dir"], "metrics", "classical_compare.json"))


def run_fraction(cfg, Ftr, ytr, Fva, yva, Fte, yte, fraction, Xte_raw):
    seed = cfg["seed"]
    idx = nested_subset(ytr, fraction, seed)
    best = None
    for C in cfg["classical"]["svm_grid"]["C"]:
        with Timer() as t:
            m = ClassicalModel(cfg, C=C).fit(Ftr[idx], ytr[idx])
        sv = scores(yva, m.predict(Fva))
        print(f"  f={fraction} C={C} val={sv} fit={t.elapsed:.0f}s", flush=True)
        if best is None or sv["macro_f1"] > best[0]["macro_f1"]:
            best = (sv, m, C, t.elapsed)
    sv, m, C, fit_t = best
    m.calibrate(Fva, yva)
    pred = m.predict(Fte)                       # test : une seule fois, après sélection
    st = scores(yte, pred)
    # latence CPU par image (extraction des descripteurs + prédiction), 200 images
    with Timer() as tl:
        for x in Xte_raw[:200]:
            m.predict(extract_one(x, cfg)[None])
    res = {"method": "HOG+LBP+SVM", "fraction": fraction, "n_train": int(len(idx)),
           "C": C, "val_accuracy": sv["accuracy"], "val_macro_f1": sv["macro_f1"],
           "test_accuracy": st["accuracy"], "test_macro_f1": st["macro_f1"],
           "train_time_s": round(fit_t, 1), "latency_ms": round(1000 * tl.elapsed / 200, 2),
           "n_support_vectors": int(m.svm.n_support_.sum()), "n_features": int(Ftr.shape[1])}
    tag = f"classical_f{int(fraction * 100)}"
    if fraction == 1.0:
        path = os.path.join(cfg["out_dir"], "checkpoints", "classical_model.joblib")
        joblib.dump(m, path, compress=3)
        res["size_mb"] = round(os.path.getsize(path) / 1e6, 2)
        np.save(os.path.join(cfg["out_dir"], "metrics", "classical_test_pred.npy"), pred)
    save_json(res, os.path.join(cfg["out_dir"], "metrics", tag + ".json"))
    print(res, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--C", type=float, help="fixe C (saute la recherche sur grille, plus rapide)")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config); set_seed(cfg["seed"])
    if a.C:
        cfg["classical"]["svm_grid"]["C"] = [a.C]
    Xtr, ytr, Xva, yva, Xte, yte = get_splits(cfg["data_dir"], cfg["out_dir"], cfg["seed"], cfg["dataset"]["val_size"])
    Ftr, Fva, Fte = (cached_features(n, X, cfg) for n, X in [("train", Xtr), ("val", Xva), ("test", Xte)])
    print("features:", Ftr.shape)
    if a.compare:
        compare_classifiers(cfg, Ftr, ytr, Fva, yva)
    if a.fraction:
        run_fraction(cfg, Ftr, ytr, Fva, yva, Fte, yte, a.fraction, Xte)


if __name__ == "__main__":
    # on repasse par le module importé pour que joblib enregistre la classe sous src.classical_baseline
    from src.classical_baseline import main as _main
    _main()
