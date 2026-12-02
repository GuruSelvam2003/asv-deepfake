"""Classify any audio file as REAL (bonafide) or FAKE (spoof) with a trained checkpoint.

Long clips are cut into overlapping 4 s windows (the length the model was trained on),
each window is scored, and the clip score is the mean window score. Short clips are
repeat-padded exactly as in training.

Examples:
    python predict.py runs/resnet18_mel/best.pt  my_voice.wav  another.mp3
    python predict.py --ckpt runs/cnn_mel/best.pt  --stats cache/stats_mel.npz  clip.flac

Needs the train-set normalization stats (stats_<feature>.npz). It looks in the run
folder first, then in cache/, so copy cache/stats_mel.npz into the run folder to make
it self-contained.
"""
import argparse
import json
import os

import numpy as np
import torch

from src import features as fe
from src.engine import get_device, load_checkpoint

WIN = 4 * fe.SR       # model input length in samples (64000)
HOP = 2 * fe.SR       # 50 % overlap between windows (32000)


class Detector:
    def __init__(self, ckpt, stats=None, threshold=None, device=None):
        self.device = device or get_device()
        self.model, self.args = load_checkpoint(ckpt, self.device)
        self.feature = self.args["feature"]
        run_dir = os.path.dirname(os.path.abspath(ckpt))

        stats = stats or self._find_stats(run_dir)
        st = np.load(stats)
        self.mean = st["mean"][:, None].astype(np.float32)
        self.std  = st["std"][:, None].astype(np.float32)

        # Decision threshold: dev-set EER threshold if evaluate.py has been run, else 0.
        if threshold is None:
            threshold = 0.0
            mj = os.path.join(run_dir, "metrics.json")
            if os.path.exists(mj):
                threshold = float(json.load(open(mj))["dev"]["eer_threshold"])
        self.threshold = threshold

    def _find_stats(self, run_dir):
        name = f"stats_{self.feature}.npz"
        for p in (os.path.join(run_dir, name),
                  os.path.join(self.args.get("cache_dir", "cache"), name),
                  os.path.join("cache", name)):
            if os.path.exists(p):
                return p
        raise FileNotFoundError(
            f"Could not find {name}. Pass --stats, or copy cache/{name} into {run_dir}/")

    @staticmethod
    def load(path):
        """Load any common format (wav/flac/ogg/mp3/m4a) as 16 kHz mono float32."""
        try:
            return fe.load_audio(path)                  # soundfile: wav, flac, ogg
        except Exception:
            import librosa                              # fallback: audioread/ffmpeg (mp3, m4a, …)
            wav, _ = librosa.load(path, sr=fe.SR, mono=True)
            return wav.astype(np.float32)

    def windows(self, wav):
        """Split wav into overlapping 4 s chunks; always cover the tail."""
        if len(wav) <= WIN:
            return [fe.fix_length(wav)], [0.0]
        starts = list(range(0, len(wav) - WIN + 1, HOP))
        if starts[-1] + WIN < len(wav):         # final window aligned to end
            starts.append(len(wav) - WIN)
        return [wav[s:s + WIN] for s in starts], [s / fe.SR for s in starts]

    @torch.no_grad()
    def score_wav(self, wav):
        chunks, starts = self.windows(wav)
        x = np.stack([(fe.extract(c, self.feature) - self.mean) / self.std
                      for c in chunks])
        x = torch.from_numpy(x).unsqueeze(1).to(self.device)
        scores = self.model(x).float().cpu().numpy().ravel()
        return float(scores.mean()), scores, np.array(starts)

    def predict(self, path):
        wav = self.load(path)
        if len(wav) < fe.SR // 2:
            raise ValueError(
                f"{path}: clip is shorter than 0.5 s; "
                "record at least a few seconds of speech.")
        score, win_scores, starts = self.score_wav(wav)
        margin = score - self.threshold
        return {
            "file":            os.path.basename(path),
            "duration_s":      round(len(wav) / fe.SR, 2),
            "verdict":         "REAL (bonafide)" if margin >= 0 else "FAKE (spoof)",
            "score":           round(score, 3),
            "threshold":       round(self.threshold, 3),
            "margin":          round(margin, 3),
            "windows":         len(win_scores),
            "fake_windows":    int((win_scores < self.threshold).sum()),
            "window_scores":   win_scores.round(3).tolist(),
            "window_starts_s": starts.round(2).tolist(),
            "wav":             wav,          # kept for app.py; not printed in CLI
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Predict REAL/FAKE for one or more audio files.")
    ap.add_argument("files", nargs="+", help="Audio files to analyze")
    ap.add_argument("--ckpt",      default="runs/resnet18_mel/best.pt",
                    help="Checkpoint path (default: runs/resnet18_mel/best.pt)")
    ap.add_argument("--stats",     default=None,
                    help="Path to stats_mel.npz (auto-detected if omitted)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="score >= threshold -> REAL  (default: dev EER threshold)")
    a = ap.parse_args()
    det = Detector(a.ckpt, a.stats, a.threshold)
    print(f"model={det.args['model']}  feature={det.feature}  "
          f"threshold={det.threshold:.3f}\n")
    for f in a.files:
        try:
            r = det.predict(f)
            print(f"{r['file']:<40} {r['verdict']:<18} score={r['score']:>8.3f}  "
                  f"margin={r['margin']:>+7.3f}  "
                  f"({r['fake_windows']}/{r['windows']} windows fake, {r['duration_s']} s)")
        except Exception as e:
            print(f"{os.path.basename(f):<40} ERROR: {e}")
