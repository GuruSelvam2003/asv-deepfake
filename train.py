"""Step 2: train a CNN on cached log-spectrograms.

Example:
    python train.py --cache_dir cache_dummy --epochs 5 --out runs_dummy/cnn --workers 0
    python train.py --cache_dir cache --feature mel --model cnn --spec_augment --epochs 20 --out runs/cnn_mel
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data import SpecDataset
from src.engine import get_device, set_seed, make_loader, predict
from src.metrics import compute_eer
from src.models import build_model, count_params


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.float().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


def main(a):
    set_seed(a.seed)
    device = get_device()
    print(f"Device: {device}")
    os.makedirs(a.out, exist_ok=True)

    train_ds = SpecDataset(a.cache_dir, "train", a.feature, spec_augment=a.spec_augment,
                           limit=a.train_limit)
    dev_ds = SpecDataset(a.cache_dir, "dev", a.feature)

    # Class imbalance: n_spoof >> n_bonafide in ASVspoof 2019
    labels = train_ds.labels()
    n_bona = int(labels.sum())
    n_spoof = int((1 - labels).sum())
    pos_weight = torch.tensor([n_spoof / max(n_bona, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_loader = make_loader(train_ds, a.batch_size, shuffle=True, workers=a.workers)
    dev_loader = make_loader(dev_ds, a.batch_size, workers=a.workers)

    model = build_model(a.model).to(device)
    print(f"Model: {a.model}, params: {count_params(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=a.epochs, eta_min=1e-6)

    history = []
    best_eer = float("inf")
    best_path = os.path.join(a.out, "best.pt")

    for epoch in range(1, a.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        dev_scores = predict(model, dev_loader, device)
        dev_labels = dev_ds.labels()
        dev_eer, _ = compute_eer(dev_scores, dev_labels)
        scheduler.step()

        row = {"epoch": epoch, "train_loss": train_loss,
               "dev_eer_%": 100 * dev_eer,
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"Epoch {epoch:3d}/{a.epochs} | loss={train_loss:.4f} | "
              f"dev_EER={100 * dev_eer:.2f}% | lr={row['lr']:.2e}")

        if dev_eer < best_eer:
            best_eer = dev_eer
            torch.save({"state_dict": model.state_dict(),
                        "args": vars(a),
                        "best_eer": best_eer,
                        "epoch": epoch}, best_path)
            print(f"  -> saved best (EER={100 * best_eer:.2f}%)")

    df = pd.DataFrame(history)
    df.to_csv(os.path.join(a.out, "history.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(df.epoch, df.train_loss, color="tab:blue", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("BCE loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(df.epoch, df["dev_eer_%"], color="tab:orange", label="dev EER%")
    ax2.set_ylabel("dev EER (%)", color="tab:orange")
    ax1.set_title(f"{a.model} on {a.feature}: best dev EER = {100 * best_eer:.2f}%")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "training_curve.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    print(f"Done. Best dev EER: {100 * best_eer:.2f}%  checkpoint: {best_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--feature", default="mel", choices=["mel", "linear"])
    ap.add_argument("--model", default="cnn", choices=["cnn", "lcnn", "resnet18"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--spec_augment", action="store_true")
    ap.add_argument("--out", default="runs/cnn_mel")
    ap.add_argument("--workers", type=int, default=0,
                    help="0=sequential DataLoader (recommended on Windows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_limit", type=int, default=None,
                    help="subsample train set to this many examples (stratified); "
                         "useful for quick comparison runs on CPU")
    main(ap.parse_args())
