"""Step 3: evaluate a trained checkpoint on dev/eval: EER, AUC, accuracy, per-attack EER.

Example:
    python evaluate.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --splits dev eval
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_curve

from src.data import SpecDataset
from src.engine import get_device, make_loader, predict, load_checkpoint
from src.metrics import summarize, per_attack_eer


def main(a):
    device = get_device()
    model, targs = load_checkpoint(a.ckpt, device)
    out_dir = a.out or os.path.dirname(a.ckpt)
    feature = targs["feature"]
    results = {}

    for split in a.splits:
        ds = SpecDataset(a.cache_dir, split, feature)
        scores = predict(model, make_loader(ds, a.batch_size, workers=a.workers), device)
        labels, attacks = ds.labels(), ds.meta["attack"].values

        m = summarize(scores, labels)
        results[split] = m
        print(f"\n== {split} ==")
        for k, v in m.items():
            print(f"  {k:>18}: {v:.4f}" if isinstance(v, float) else f"  {k:>18}: {v}")

        pa = per_attack_eer(scores, labels, attacks)
        pa.to_csv(os.path.join(out_dir, f"{split}_per_attack_eer.csv"), index=False)
        print(pa.to_string(index=False))

        sc = ds.meta[["utt", "attack", "key"]].copy()
        sc["score"] = scores
        sc.to_csv(os.path.join(out_dir, f"{split}_scores.txt"), sep=" ", index=False, header=False)
        plot_split(scores, labels, m, pa, split, out_dir)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote metrics/plots to {out_dir}")


def plot_split(scores, labels, m, pa, split, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    # score distributions
    ax = axes[0]
    ax.hist(scores[labels == 1], bins=60, alpha=0.6, density=True, label="bonafide")
    ax.hist(scores[labels == 0], bins=60, alpha=0.6, density=True, label="spoof")
    ax.axvline(m["eer_threshold"], color="k", ls="--", lw=1, label="EER threshold")
    ax.set_title(f"{split} score distribution"); ax.set_xlabel("score (logit)"); ax.legend()
    # ROC
    ax = axes[1]
    fpr, tpr, _ = roc_curve(labels, scores)
    ax.plot(fpr, tpr, label=f"AUC={m['auc']:.4f}, EER={m['eer_%']:.2f}%")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False acceptance rate (spoof accepted)")
    ax.set_ylabel("True acceptance rate (bonafide)")
    ax.set_title(f"{split} ROC"); ax.legend(loc="lower right")
    # per-attack EER
    ax = axes[2]
    ax.bar(pa["attack"], pa["eer_%"], color="tab:purple")
    ax.set_title(f"{split} EER per attack"); ax.set_ylabel("EER (%)")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{split}_eval_plots.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--splits", nargs="+", default=["dev", "eval"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
