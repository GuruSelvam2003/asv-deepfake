"""Step 1: convert ASVspoof 2019 LA audio into cached log-spectrograms.

Example:
    python prepare_features.py --la_root dummy_LA --cache_dir cache_dummy --workers 0
    python prepare_features.py --la_root LA --cache_dir cache --feature mel
    python prepare_features.py --la_root LA --cache_dir cache --feature mel \
        --limit train=8000 dev=4000 eval=15000      # faster, stratified subset

Output per split:  cache/{split}_{feature}.npy (float16 memmap, N x F x T)
                   cache/{split}_{feature}_meta.csv
and train-set per-bin normalization stats: cache/stats_{feature}.npz
"""
import argparse
import os

import numpy as np
from tqdm import tqdm

from src import features as fe
from src.data import read_protocol, stratified_limit, cache_paths, stats_path


def _featurize(args):
    path, feature = args
    wav = fe.fix_length(fe.load_audio(path))
    return fe.extract(wav, feature).astype(np.float16)


def build_split(la_root, cache_dir, split, feature, limit, workers):
    df = stratified_limit(read_protocol(la_root, split), limit)
    npy, meta_csv, shape_npy = cache_paths(cache_dir, split, feature)
    if os.path.exists(npy) and os.path.exists(meta_csv):
        print(f"[{split}] cache exists, skipping ({npy})")
        return
    shape = (len(df), fe.n_freq_bins(feature), fe.n_frames())
    print(f"[{split}] {len(df)} files "
          f"({df.label.sum()} bonafide / {(1 - df.label).sum()} spoof) -> {shape}, "
          f"{np.prod(shape) * 2 / 1e9:.2f} GB")
    mm = np.memmap(npy + ".tmp", dtype=np.float16, mode="w+", shape=shape)
    jobs = [(p, feature) for p in df.path]

    if workers <= 1:
        # Sequential fallback — safe on Windows and when workers=0
        for i, job in enumerate(tqdm(jobs, total=len(jobs), desc=split)):
            mm[i] = _featurize(job)
    else:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, x in enumerate(tqdm(pool.imap(_featurize, jobs, chunksize=32),
                                       total=len(jobs), desc=split)):
                mm[i] = x

    mm.flush()
    del mm
    os.replace(npy + ".tmp", npy)
    np.save(shape_npy, np.array(shape))
    df.drop(columns=["path"]).to_csv(meta_csv, index=False)


def build_stats(cache_dir, feature):
    npy, _, shape_npy = cache_paths(cache_dir, "train", feature)
    shape = tuple(np.load(shape_npy))
    mm = np.memmap(npy, dtype=np.float16, mode="r", shape=shape)
    s = np.zeros(shape[1], np.float64)
    ss = np.zeros(shape[1], np.float64)
    n = 0
    for i in range(0, shape[0], 512):
        x = mm[i:i + 512].astype(np.float64)
        s += x.sum(axis=(0, 2))
        ss += (x ** 2).sum(axis=(0, 2))
        n += x.shape[0] * x.shape[2]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-8))
    np.savez(stats_path(cache_dir, feature), mean=mean, std=std)
    print(f"saved normalization stats -> {stats_path(cache_dir, feature)}")


def parse_limits(items):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = int(v)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--la_root", required=True,
                    help="folder containing ASVspoof2019_LA_train, ..._cm_protocols")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--feature", default="mel", choices=["mel", "linear"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "eval"])
    ap.add_argument("--limit", nargs="*",
                    help="e.g. train=8000 eval=15000 (stratified subsample)")
    ap.add_argument("--workers", type=int, default=0,
                    help="0=sequential (recommended on Windows)")
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    limits = parse_limits(a.limit)
    for sp in a.splits:
        build_split(a.la_root, a.cache_dir, sp, a.feature, limits.get(sp), a.workers)
    if "train" in a.splits or not os.path.exists(stats_path(a.cache_dir, a.feature)):
        build_stats(a.cache_dir, a.feature)
