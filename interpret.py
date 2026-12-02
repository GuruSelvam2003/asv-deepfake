"""Step 4: which frequency bands does the detector rely on?

Three complementary analyses (run on a stratified subset of the eval set):
  1. Band occlusion  (necessity):  mask one band -> how much does EER get worse?
  2. Band keep-only  (sufficiency): keep only one band -> how good is EER with just it?
  3. Gradient saliency: mean |d score / d input| per frequency bin, split by class,
     plus example spectrogram/saliency overlays.

Example:
    python interpret.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --split eval --n 5000
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from src import features as fe
from src.data import SpecDataset
from src.engine import get_device, make_loader, predict, load_checkpoint
from src.metrics import compute_eer


def stratified_indices(labels, n, seed=0):
    rng = np.random.RandomState(seed)
    if n is None or n >= len(labels):
        return np.arange(len(labels))
    idx = []
    for c in (0, 1):
        pool = np.where(labels == c)[0]
        k = max(1, int(round(n * len(pool) / len(labels))))
        idx.append(rng.choice(pool, min(k, len(pool)), replace=False))
    return np.sort(np.concatenate(idx))


def band_edges(n_bins, n_bands):
    e = np.linspace(0, n_bins, n_bands + 1).round().astype(int)
    return list(zip(e[:-1], e[1:]))


def band_label(freqs, lo, hi):
    f0, f1 = freqs[lo], freqs[hi - 1]
    fmt = lambda f: f"{f / 1000:.1f}k" if f >= 1000 else f"{f:.0f}"
    return f"{fmt(f0)}-{fmt(f1)}"


def band_analysis(model, loader, labels, device, n_bins, n_bands, freqs):
    base = compute_eer(predict(model, loader, device), labels)[0] * 100
    rows = []
    for lo, hi in band_edges(n_bins, n_bands):
        def occlude(x, lo=lo, hi=hi):
            x = x.clone(); x[:, :, lo:hi, :] = 0.0; return x   # 0 = train mean after normalization

        def keep_only(x, lo=lo, hi=hi):
            y = torch.zeros_like(x); y[:, :, lo:hi, :] = x[:, :, lo:hi, :]; return y

        eer_occ = compute_eer(predict(model, loader, device, occlude), labels)[0] * 100
        eer_keep = compute_eer(predict(model, loader, device, keep_only), labels)[0] * 100
        rows.append({"band": band_label(freqs, lo, hi), "bins": f"{lo}-{hi - 1}",
                     "eer_occluded_%": eer_occ, "delta_eer_%": eer_occ - base,
                     "eer_band_only_%": eer_keep})
        print(rows[-1])
    return base, pd.DataFrame(rows)


def saliency(model, ds, idx, device, batch=32):
    """Mean |gradient| of the bonafide score w.r.t. the input, per frequency bin."""
    model.eval()
    sums = {0: None, 1: None}
    counts = {0: 0, 1: 0}
    for s in range(0, len(idx), batch):
        xs, ys = zip(*[ds[i] for i in idx[s:s + batch]])
        x = torch.stack(xs).to(device).requires_grad_(True)
        y = np.array(ys)
        model(x).sum().backward()
        g = x.grad.abs().mean(dim=3).squeeze(1).detach().cpu().numpy()   # (B, F)
        for c in (0, 1):
            if (y == c).any():
                part = g[y == c].sum(0)
                sums[c] = part if sums[c] is None else sums[c] + part
                counts[c] += int((y == c).sum())
    return {c: sums[c] / max(1, counts[c]) for c in (0, 1)}


def example_maps(model, ds, idx, device, out_path, freqs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ds.labels()
    picks = [idx[labels[idx] == 1][0], idx[labels[idx] == 0][0]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for row, i in enumerate(picks):
        x, y = ds[i]
        xb = x.unsqueeze(0).to(device).requires_grad_(True)
        score = model(xb)
        score.sum().backward()
        sal = xb.grad.abs().squeeze().cpu().numpy()
        ext = [0, x.shape[-1] * fe.HOP / fe.SR, 0, x.shape[1]]
        axes[row, 0].imshow(x.squeeze().numpy(), origin="lower", aspect="auto", extent=ext)
        axes[row, 0].set_title(f"{'bonafide' if y else 'spoof (' + ds.meta.at[i, 'attack'] + ')'}"
                               f" | score={score.item():.2f}")
        axes[row, 1].imshow(sal, origin="lower", aspect="auto", extent=ext, cmap="magma")
        axes[row, 1].set_title("|gradient| saliency")
        for ax in axes[row]:
            ticks = np.linspace(0, x.shape[1] - 1, 5).astype(int)
            ax.set_yticks(ticks); ax.set_yticklabels([f"{freqs[t]:.0f}" for t in ticks])
            ax.set_ylabel("Hz"); ax.set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    model, targs = load_checkpoint(a.ckpt, device)
    feature = targs["feature"]
    out_dir = a.out or os.path.join(os.path.dirname(a.ckpt), "interpret")
    os.makedirs(out_dir, exist_ok=True)

    ds = SpecDataset(a.cache_dir, a.split, feature)
    idx = stratified_indices(ds.labels(), a.n)
    labels = ds.labels()[idx]
    loader = make_loader(Subset(ds, idx), a.batch_size, workers=a.workers)
    freqs = fe.bin_frequencies(feature)
    n_bins = fe.n_freq_bins(feature)

    # 1+2. band occlusion / keep-only
    base, bands = band_analysis(model, loader, labels, device, n_bins, a.n_bands, freqs)
    bands.to_csv(os.path.join(out_dir, "band_analysis.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].bar(bands.band, bands["delta_eer_%"], color="tab:red")
    ax[0].set_title(f"EER increase when band is masked (baseline {base:.2f}%)")
    ax[0].set_ylabel("Δ EER (pp)"); ax[0].set_xlabel("band (Hz)")
    ax[1].bar(bands.band, bands["eer_band_only_%"], color="tab:blue")
    ax[1].axhline(50, color="k", ls=":", lw=0.8)
    ax[1].set_title("EER using ONLY this band"); ax[1].set_ylabel("EER (%)"); ax[1].set_xlabel("band (Hz)")
    for x in ax: x.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "band_analysis.png"), dpi=150); plt.close(fig)

    # 3. saliency profile per class
    sal_idx = idx[:a.n_saliency] if a.n_saliency < len(idx) else idx
    sal = saliency(model, ds, sal_idx, device, batch=1)  # batch=1 avoids OOM on CPU
    pd.DataFrame({"freq_hz": freqs, "saliency_bonafide": sal[1], "saliency_spoof": sal[0]}) \
        .to_csv(os.path.join(out_dir, "saliency_profile.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(freqs, sal[1], label="bonafide")
    ax.plot(freqs, sal[0], label="spoof")
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("mean |∂score/∂input|")
    ax.set_title("Gradient saliency by frequency"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "saliency_profile.png"), dpi=150); plt.close(fig)

    example_maps(model, ds, idx, device, os.path.join(out_dir, "saliency_examples.png"), freqs)
    print(f"wrote interpretability outputs to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--n", type=int, default=5000, help="stratified subset size")
    ap.add_argument("--n_saliency", type=int, default=1000)
    ap.add_argument("--n_bands", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
