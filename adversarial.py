"""Step 5 (cyber angle): how robust is the detector to an adaptive attacker?

Threat model: the attacker owns a spoofed clip and wants the detector to accept it as
bonafide. We run white-box FGSM / PGD in the (normalized) spectrogram domain on the
spoofed samples only, and report EER and attack success rate vs. perturbation size.

Note for the report: feature-space attacks are an optimistic (strong) attacker - a real
attacker must perturb the waveform and survive the phone channel - so these numbers
are an upper bound on vulnerability.

Example:
    python adversarial.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --split eval --n 3000
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from src.data import SpecDataset
from src.engine import get_device, make_loader, load_checkpoint
from src.metrics import compute_eer
from interpret import stratified_indices


def attack_batch(model, x, y, eps, steps, alpha):
    """Push spoof samples (y==0) toward a higher bonafide score within an L-inf ball."""
    if eps == 0:
        return x
    mask = (y == 0).float().view(-1, 1, 1, 1)
    x_adv = x.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        score = model(x_adv)
        grad, = torch.autograd.grad(score.sum(), x_adv)
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign() * mask
            x_adv = x + (x_adv - x).clamp(-eps, eps)
    return x_adv.detach()


def run(model, loader, device, eps, steps):
    model.eval()
    alpha = eps if steps == 1 else 2.5 * eps / steps
    scores, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        xa = attack_batch(model, x, y, eps, steps, alpha)
        with torch.no_grad():
            scores.append(model(xa).cpu())
        labels.append(y.cpu())
    return torch.cat(scores).numpy(), torch.cat(labels).numpy()


def main(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    model, targs = load_checkpoint(a.ckpt, device)
    out_dir = a.out or os.path.join(os.path.dirname(a.ckpt), "adversarial")
    os.makedirs(out_dir, exist_ok=True)
    ds = SpecDataset(a.cache_dir, a.split, targs["feature"])
    idx = stratified_indices(ds.labels(), a.n)
    loader = make_loader(Subset(ds, idx), a.batch_size, workers=a.workers)

    clean_scores, labels = run(model, loader, device, 0.0, 1)
    _, thr = compute_eer(clean_scores, labels)   # threshold fixed on clean data (deployed system)
    rows = []
    for name, steps in [("FGSM", 1), ("PGD-10", 10)]:
        for eps in a.eps:
            s, l = run(model, loader, device, eps, steps)
            spoof = s[l == 0]
            rows.append({"attack": name, "eps": eps,
                         "eer_%": 100 * compute_eer(s, l)[0],
                         "spoof_accepted_%": 100 * float((spoof >= thr).mean())})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "adversarial.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, g in df.groupby("attack"):
        ax[0].plot(g.eps, g["eer_%"], "o-", label=name)
        ax[1].plot(g.eps, g["spoof_accepted_%"], "o-", label=name)
    ax[0].set_ylabel("EER (%)"); ax[1].set_ylabel("spoofs accepted at clean EER threshold (%)")
    for x in ax:
        x.set_xlabel("ε (L∞, normalized spectrogram units)"); x.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "adversarial.png"), dpi=150); plt.close(fig)
    print(f"wrote adversarial results to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
