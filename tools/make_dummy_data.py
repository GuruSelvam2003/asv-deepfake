"""Create a tiny fake ASVspoof 2019 LA dataset for smoke tests.

Output layout mirrors the real LA folder so the same code paths are exercised.
Spoof clips contain a planted 5.5-7 kHz tone so band analysis should point there.

Example:
    python tools/make_dummy_data.py --out dummy_LA --n 300
"""
import argparse
import os
import numpy as np


def _write_flac(path, wav, sr=16000):
    try:
        import soundfile as sf
        sf.write(path, wav, sr, format="flac", subtype="PCM_16")
    except Exception:
        # Fallback: write as WAV with .flac extension (works for smoke tests)
        import wave, struct
        pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)
        wav_path = path[:-5] + ".wav" if path.endswith(".flac") else path + ".wav"
        with wave.open(wav_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.rename(wav_path, path)


def _make_bonafide(sr=16000, dur=4.0, rng=None):
    rng = rng or np.random.RandomState(0)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = (0.5 * np.sin(2 * np.pi * 150 * t)
           + 0.3 * np.sin(2 * np.pi * 300 * t)
           + 0.2 * np.sin(2 * np.pi * 600 * t))
    wav += 0.05 * rng.randn(len(t)).astype(np.float32)
    return (wav / (np.abs(wav).max() + 1e-8) * 0.9).astype(np.float32)


def _make_spoof(sr=16000, dur=4.0, rng=None):
    """Spoof has a planted 5.5-7 kHz tone (the 'artifact')."""
    rng = rng or np.random.RandomState(1)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = 0.4 * np.sin(2 * np.pi * 100 * t)
    wav += 0.35 * np.sin(2 * np.pi * 6000 * t)   # planted artifact
    wav += 0.05 * rng.randn(len(t)).astype(np.float32)
    return (wav / (np.abs(wav).max() + 1e-8) * 0.9).astype(np.float32)


def main(a):
    rng = np.random.RandomState(42)
    sr = a.sr
    attacks = ["A01", "A02", "A03", "A04", "A05", "A06"]
    n_bona = max(1, a.n // 10)
    n_spoof = a.n - n_bona

    for split in ["train", "dev", "eval"]:
        audio_dir = os.path.join(a.out, f"ASVspoof2019_LA_{split}", "flac")
        proto_dir = os.path.join(a.out, "ASVspoof2019_LA_cm_protocols")
        os.makedirs(audio_dir, exist_ok=True)
        os.makedirs(proto_dir, exist_ok=True)

        rows = []
        for i in range(n_bona):
            utt = f"LA_T_{split}_{i:06d}"
            _write_flac(os.path.join(audio_dir, f"{utt}.flac"), _make_bonafide(sr, rng=rng))
            rows.append(f"LA_0001 {utt} - - bonafide")
        for i in range(n_spoof):
            atk = attacks[i % len(attacks)]
            utt = f"LA_T_{split}_s{i:06d}"
            _write_flac(os.path.join(audio_dir, f"{utt}.flac"), _make_spoof(sr, rng=rng))
            rows.append(f"LA_0001 {utt} - {atk} spoof")

        rng.shuffle(rows)
        proto_name = {
            "train": "ASVspoof2019.LA.cm.train.trn.txt",
            "dev":   "ASVspoof2019.LA.cm.dev.trl.txt",
            "eval":  "ASVspoof2019.LA.cm.eval.trl.txt",
        }[split]
        with open(os.path.join(proto_dir, proto_name), "w") as f:
            f.write("\n".join(rows) + "\n")
        print(f"[{split}] {n_bona} bonafide + {n_spoof} spoof written")

    print(f"Dummy dataset ready at: {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dummy_LA")
    ap.add_argument("--n", type=int, default=300,
                    help="approx utterances per split")
    ap.add_argument("--sr", type=int, default=16000)
    main(ap.parse_args())
