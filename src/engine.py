"""Shared helpers: device selection, inference, checkpoint loading."""
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from .models import build_model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(ds, batch_size, shuffle=False, workers=2):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      persistent_workers=workers > 0)


@torch.no_grad()
def predict(model, loader, device, transform=None):
    """Return bonafide scores (logits) for every item in the loader."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        if transform is not None:
            x = transform(x)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["args"]["model"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["args"]
