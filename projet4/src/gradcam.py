"""Grad-CAM sur la dernière couche convolutive du CNN."""
import numpy as np, torch, torch.nn.functional as F


def grad_cam(model, x, target=None):
    """x : tenseur (1,1,28,28). Retourne (carte 28x28 normalisée dans [0,1], classe, probabilités)."""
    model.eval()
    store = {}
    layer = model.features[model.last_conv_idx]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    logits = model(x)
    c = int(logits.argmax(1)) if target is None else int(target)
    model.zero_grad(); logits[0, c].backward()
    h1.remove(); h2.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, c, torch.softmax(logits.detach(), 1)[0].numpy()
