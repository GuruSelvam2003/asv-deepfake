"""ASVspoof 2019 LA protocol parsing and a cached-spectrogram PyTorch Dataset.

Label convention (same as ASVspoof): 1 = bonafide (genuine), 0 = spoof.
Scores produced by the model are "bonafide-ness": higher = more likely genuine.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PROTOCOL_FILES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
AUDIO_DIRS = {
    "train": "ASVspoof2019_LA_train",
    "dev": "ASVspoof2019_LA_dev",
    "eval": "ASVspoof2019_LA_eval",
}


def read_protocol(la_root, split):
    """Parse a CM protocol file.

    Each line looks like:  LA_0079 LA_T_1138215 - - bonafide
                           LA_0079 LA_T_1271820 - A01 spoof
    """
    path = os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", PROTOCOL_FILES[split])
    df = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["speaker", "utt", "_", "attack", "key"])
    df["attack"] = df["attack"].replace("-", "bonafide")
    df["label"] = (df["key"] == "bonafide").astype(np.int64)
    df["path"] = df["utt"].map(
        lambda u: os.path.join(la_root, AUDIO_DIRS[split], "flac", f"{u}.flac"))
    return df[["speaker", "utt", "attack", "key", "label", "path"]]


def stratified_limit(df, limit, seed=0):
    """Keep at most `limit` rows while preserving the bonafide/spoof ratio.

    Uses explicit per-class sampling to avoid pandas 3.0 groupby.apply()
    dropping the groupby column from the result.
    """
    if limit is None or limit >= len(df):
        return df.reset_index(drop=True)
    parts = []
    for c in df["label"].unique():
        g = df[df["label"] == c]
        k = max(1, int(round(limit * len(g) / len(df))))
        parts.append(g.sample(min(k, len(g)), random_state=seed))
    import pandas as _pd
    out = _pd.concat(parts)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def cache_paths(cache_dir, split, feature):
    base = os.path.join(cache_dir, f"{split}_{feature}")
    return base + ".npy", base + "_meta.csv", base + "_shape.npy"


def stats_path(cache_dir, feature):
    return os.path.join(cache_dir, f"stats_{feature}.npz")


class SpecDataset(Dataset):
    """Reads pre-computed log-spectrograms from a float16 memmap."""

    def __init__(self, cache_dir, split, feature="mel", spec_augment=False, limit=None):
        self.npy, meta_csv, shape_npy = cache_paths(cache_dir, split, feature)
        meta = pd.read_csv(meta_csv).reset_index(drop=True)
        meta["_orig_idx"] = np.arange(len(meta))  # preserve memmap row after any subsample
        if limit is not None:
            meta = stratified_limit(meta, limit)
        self.meta = meta.reset_index(drop=True)
        self.shape = tuple(np.load(shape_npy))
        st = np.load(stats_path(cache_dir, feature))
        self.mean = st["mean"][:, None].astype(np.float32)   # per-frequency-bin
        self.std = st["std"][:, None].astype(np.float32)
        self.spec_augment = spec_augment
        self._mm = None  # opened lazily so each DataLoader worker gets its own handle

    def __len__(self):
        return len(self.meta)

    def _array(self):
        if self._mm is None:
            self._mm = np.memmap(self.npy, dtype=np.float16, mode="r", shape=self.shape)
        return self._mm

    def labels(self):
        return self.meta["label"].values

    def __getitem__(self, i):
        orig_i = int(self.meta.at[i, "_orig_idx"])
        x = np.asarray(self._array()[orig_i], dtype=np.float32)
        x = (x - self.mean) / self.std
        if self.spec_augment:
            x = spec_augment(x)
        return torch.from_numpy(x).unsqueeze(0), int(self.meta.at[i, "label"])


def spec_augment(x, n_freq_masks=1, max_f=8, n_time_masks=1, max_t=40, rng=np.random):
    """SpecAugment-style masking (fills with 0 = the normalized mean)."""
    x = x.copy()
    F, T = x.shape
    for _ in range(n_freq_masks):
        f = rng.randint(0, max_f + 1)
        f0 = rng.randint(0, max(1, F - f))
        x[f0:f0 + f, :] = 0.0
    for _ in range(n_time_masks):
        t = rng.randint(0, max_t + 1)
        t0 = rng.randint(0, max(1, T - t))
        x[:, t0:t0 + t] = 0.0
    return x
