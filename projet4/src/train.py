"""Entraînement d'un CNN. Le meilleur modèle est conservé selon la macro-F1 de VALIDATION ;
le test est évalué une seule fois, après sélection.
Exemples :
    python -m src.train --fraction 1.0 --augment --name cnn_f100_aug
    python -m src.train --fraction 1.0 --no-bn --name abl_nobn
"""
import argparse, copy, os, time
import numpy as np, torch, torch.nn as nn
from .utils import load_config, set_seed, save_json, scores, Timer
from .datasets import get_splits, nested_subset, augment_batch
from .models import SmallCNN, count_params

torch.set_num_threads(max(1, os.cpu_count() or 1))


def to_tensor(X):
    return torch.from_numpy(X).float().div(255.0).unsqueeze(1)


@torch.no_grad()
def predict(model, X, bs=1000):
    model.eval()
    out = [model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]
    return torch.cat(out)


def measure_latency(model, X, n=200):
    model.eval()
    with torch.no_grad():
        for x in X[:10]:
            model(to_tensor(x[None]))
        with Timer() as t:
            for x in X[:n]:
                model(to_tensor(x[None]))
    return 1000 * t.elapsed / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--augment", dest="augment", action="store_true")
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    ap.add_argument("--depth", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--no-bn", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--time-budget", type=float, default=0,
                    help="si > 0 : s'arrête proprement après ce nombre de secondes et reprend au prochain appel (utile sur CPU lent)")
    ap.set_defaults(augment=False)
    a = ap.parse_args()
    cfg = load_config(a.config); c = cfg["cnn"]
    depth = a.depth or c["depth"]
    dropout = c["dropout"] if a.dropout is None else a.dropout
    bn = (not a.no_bn) and c["batchnorm"]
    epochs = a.epochs or c["epochs"]
    set_seed(cfg["seed"]); rng = np.random.RandomState(cfg["seed"])

    Xtr, ytr, Xva, yva, Xte, yte = get_splits(cfg["data_dir"], cfg["out_dir"], cfg["seed"], cfg["dataset"]["val_size"])
    idx = nested_subset(ytr, a.fraction, cfg["seed"])
    Xs, ys = Xtr[idx], ytr[idx]
    model = SmallCNN(c["width"], depth, dropout, bn)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = to_tensor(Xs), torch.from_numpy(ys).long()
    best, best_state, hist, start_ep, prev_time = -1, None, [], 0, 0.0
    partial = os.path.join(cfg["out_dir"], "checkpoints", a.name + ".partial.pt")
    if os.path.exists(partial):                                   # reprise d'un entraînement interrompu
        st = torch.load(partial, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, best_state, hist, start_ep, prev_time = st["best"], st["best_state"], st["hist"], st["ep"], st["time"]
        rng.set_state(st["rng"]); print("reprise à l'époque", start_ep + 1)
    t0 = time.perf_counter()
    for ep in range(start_ep, epochs):
        model.train(); perm = torch.from_numpy(rng.permutation(len(Xt))); tot = 0
        for i in range(0, len(Xt), c["batch_size"]):
            b = perm[i:i + c["batch_size"]]
            xb = augment_batch(Xt[b], rng) if a.augment else Xt[b]
            loss = loss_fn(model(xb), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        sv = scores(yva, predict(model, Xva).argmax(1).numpy())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xt), **{"val_" + k: v for k, v in sv.items()}})
        print(a.name, hist[-1], flush=True)
        if sv["macro_f1"] > best:
            best, best_state = sv["macro_f1"], copy.deepcopy(model.state_dict())
        if a.time_budget and time.perf_counter() - t0 > a.time_budget and ep + 1 < epochs:
            os.makedirs(os.path.dirname(partial), exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "best": best, "best_state": best_state, "hist": hist, "ep": ep + 1,
                        "time": prev_time + time.perf_counter() - t0, "rng": rng.get_state()}, partial)
            print(f"PARTIEL : {ep + 1}/{epochs} époques faites, relancer la même commande"); return
    train_time = prev_time + time.perf_counter() - t0
    if os.path.exists(partial):
        os.remove(partial)
    model.load_state_dict(best_state)
    ck = os.path.join(cfg["out_dir"], "checkpoints", a.name + ".pt")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    torch.save({"state_dict": best_state, "width": c["width"], "depth": depth,
                "dropout": dropout, "batchnorm": bn}, ck)
    pred = predict(model, Xte).argmax(1).numpy()           # test : une seule fois
    st = scores(yte, pred)
    res = {"method": "CNN", "name": a.name, "fraction": a.fraction, "n_train": int(len(idx)),
           "augment": a.augment, "depth": depth, "dropout": dropout, "batchnorm": bn,
           "epochs": epochs, "best_val_macro_f1": best,
           "test_accuracy": st["accuracy"], "test_macro_f1": st["macro_f1"],
           "train_time_s": round(train_time, 1), "latency_ms": round(measure_latency(model, Xte), 2),
           "n_params": count_params(model), "size_mb": round(os.path.getsize(ck) / 1e6, 3),
           "history": hist}
    save_json(res, os.path.join(cfg["out_dir"], "metrics", a.name + ".json"))
    np.save(os.path.join(cfg["out_dir"], "metrics", a.name + "_test_pred.npy"), pred)
    print({k: v for k, v in res.items() if k != "history"})


if __name__ == "__main__":
    main()
