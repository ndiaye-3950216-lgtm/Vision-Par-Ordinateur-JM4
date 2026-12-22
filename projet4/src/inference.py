"""Chargement des deux modèles et prédiction d'une image (utilisé par la démo)."""
import os, time
import numpy as np, torch, joblib
from PIL import Image
from .models import SmallCNN
from .classical_baseline import extract_one, ClassicalModel  # noqa: F401 (nécessaire pour joblib)
from .gradcam import grad_cam
from .utils import load_config, CLASSES

LOW_CONF = 0.60


def load_models(cfg_path="configs/default.yaml"):
    cfg = load_config(cfg_path)
    ck = torch.load(os.path.join(cfg["out_dir"], "checkpoints", "cnn_main.pt"), weights_only=False)
    cnn = SmallCNN(ck["width"], ck["depth"], ck["dropout"], ck["batchnorm"])
    cnn.load_state_dict(ck["state_dict"]); cnn.eval()
    classical = joblib.load(os.path.join(cfg["out_dir"], "checkpoints", "classical_model.joblib"))
    return cfg, cnn, classical


def preprocess(img: Image.Image) -> np.ndarray:
    """Image quelconque -> 28x28 niveaux de gris uint8. Si le fond est clair (photo/dessin),
    on inverse pour imiter Fashion-MNIST (vêtement clair sur fond noir)."""
    g = np.array(img.convert("L").resize((28, 28), Image.LANCZOS), dtype=np.uint8)
    if g.mean() > 127:
        g = 255 - g
    return g


def predict_both(img28, cfg, cnn, classical):
    t = time.perf_counter()
    f = extract_one(img28, cfg)[None]
    p_cl = classical.predict_proba(f)[0]
    t_cl = 1000 * (time.perf_counter() - t)
    x = torch.from_numpy(img28).float().div(255)[None, None]
    t = time.perf_counter()
    with torch.no_grad():
        p_cnn = torch.softmax(cnn(x), 1)[0].numpy()
    t_cnn = 1000 * (time.perf_counter() - t)
    cam, _, _ = grad_cam(cnn, x.clone())
    return {"classical": {"probs": p_cl, "pred": int(p_cl.argmax()), "conf": float(p_cl.max()), "ms": t_cl},
            "cnn": {"probs": p_cnn, "pred": int(p_cnn.argmax()), "conf": float(p_cnn.max()), "ms": t_cnn},
            "cam": cam}
