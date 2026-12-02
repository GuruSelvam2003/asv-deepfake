# Audio Deepfake Detection Using CNNs on Spectral Representations

**AI + Cyber Security Course Project**
Srividhya Venkataraghavan, Chaitra Lingaraju, Jawahar Chandrasekaran, Guru Selvam

---

## Overview

Binary classifier — **bonafide (genuine) vs. spoof (TTS/voice-conversion)** — trained on the
ASVspoof 2019 Logical Access (LA) dataset. Audio is converted to log-mel spectrograms and
passed through a CNN. We report EER, AUC, and accuracy, break results down by attack type,
analyze which frequency bands the model relies on, and test robustness against adversarial
perturbations.

## Results (CNN, mel spectrogram, 5k training subset)

| Split | EER | AUC | Balanced Acc |
|---|---|---|---|
| Dev (attacks A01–A06) | **1.46%** | **0.9991** | 98.60% |
| Eval (A07–A19, 11 unseen + 2 known algorithms) | **10.85%** | **0.9440** | 79.29% |

### Generalization gap

The eval set contains attacks A07–A19.  Of these, **A16 and A19 use the same underlying
synthesis algorithms as A04 and A06** (which appear in training), so they behave like
"known" attacks and achieve low EERs (1.6 % and 5.1 %).  The remaining 11 attacks are
genuinely unseen, and **A17 is the hardest at 45 % EER** — barely better than a coin flip —
consistent with A17 being a voice-conversion system whose artifacts fall outside the
frequency bands the model learned from.

### Decision-threshold shift

The EER threshold calibrated on dev (0.11) does not transfer to eval (optimal ≈ 6.7).
Applying the dev threshold to eval rejects only 1.4 % of genuine voices but lets through
~39 % of spoofed clips from new attack types. This is the key security finding: a deployed
system cannot retune its threshold after training, so about 40 % of novel fakes would
evade detection. EER alone hides this.

## Project Structure

```
prepare_features.py   1. audio -> cached log-mel / log-linear spectrograms
train.py              2. train cnn | lcnn | resnet18, best epoch by dev EER
evaluate.py           3. EER / AUC / accuracy, per-attack EER, ROC + score plots
interpret.py          4. frequency-band occlusion, band-only, gradient saliency
adversarial.py        5. FGSM / PGD evasion attack on spoofed samples
tools/                helper scripts (dummy data generator, results table)
src/                  features, dataset, models, metrics, shared helpers
notebooks/            Colab pipeline notebook
runs/cnn_mel/         CNN model checkpoint + all output plots and metrics
runs/resnet18_mel/    ResNet-18 transfer-learning baseline (see below)
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the Smoke Test (no dataset needed)

```bash
python tools/make_dummy_data.py --out dummy_LA --n 300
python prepare_features.py --la_root dummy_LA --cache_dir cache_dummy --workers 0
python train.py --cache_dir cache_dummy --epochs 5 --out runs_dummy/cnn --workers 0
python evaluate.py --ckpt runs_dummy/cnn/best.pt --cache_dir cache_dummy --workers 0
```

> **Note:** The dummy-data smoke test verifies that the pipeline runs end-to-end.
> The frequency-band analysis on dummy data should not be interpreted as a real result
> because the synthetic clips differ in low-frequency content as well as the planted 5.5–7 kHz tone.

## Full Pipeline (ASVspoof 2019 LA dataset)

Download `LA.zip` from [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336).

```bash
# Feature extraction
python prepare_features.py --la_root path/to/LA --cache_dir cache \
    --limit train=5000 dev=2000 eval=5000 --workers 0

# Train
python train.py --cache_dir cache --feature mel --model cnn \
    --epochs 15 --batch_size 16 --out runs/cnn_mel --workers 0

# Transfer-learning baseline
python train.py --cache_dir cache --feature mel --model resnet18 \
    --lr 3e-4 --epochs 10 --batch_size 16 --out runs/resnet18_mel --workers 0

# Evaluate all runs
python evaluate.py --ckpt runs/cnn_mel/best.pt     --cache_dir cache --workers 0
python evaluate.py --ckpt runs/resnet18_mel/best.pt --cache_dir cache --workers 0
python tools/collect_results.py --runs runs

# Interpretability (frequency-band analysis + gradient saliency)
python interpret.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --n 3000 --workers 0

# Adversarial robustness (FGSM / PGD)
python adversarial.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --n 2000 --workers 0
```

> **Windows note:** Always use `--workers 0` to avoid multiprocessing issues.

## Design Choices

| Choice | Rationale |
|---|---|
| **4 s fixed input, repeat-padding** | Zero-padding lets the model exploit silence length as a shortcut. Repeating the signal avoids that artifact. |
| **Mel vs. linear spectrogram** | Mel compresses frequencies above ~4 kHz where many vocoder artifacts live. Comparing the two tests whether that compression hurts. |
| **Class imbalance (~1:9 spoof:bonafide)** | Handled with `BCEWithLogitsLoss(pos_weight=n_spoof/n_bonafide)`. Report EER and balanced accuracy; plain accuracy is misleading. |
| **Model selection on dev EER only** | Eval is touched once per final model to avoid leakage. |
| **Scores = logits, higher = bonafide** | Follows the ASVspoof convention. Score files are in `{split}_scores.txt`. |
| **Per-clip loudness normalization** | Each clip is scaled to its peak amplitude before spectrogram extraction (`librosa.power_to_db(ref=np.max)`). Values more than 80 dB below the peak are treated as silence. This is a local normalization choice; all cached spectrograms in this repo use it, so do not mix them with spectrograms produced by a different normalization. |

## Models

| Name | Description |
|---|---|
| `cnn` | 4-block plain CNN (main model) |
| `lcnn` | Light CNN with Max-Feature-Map activations (classic ASVspoof baseline) |
| `resnet18` | ImageNet-pretrained ResNet-18 (transfer learning) |

## Dataset

ASVspoof 2019 LA — hosted on Edinburgh DataShare (ODC-By license). Cite as:
> Todisco et al., "ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection," Interspeech 2019.
