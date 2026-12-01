# Audio Deepfake Detection Using CNNs on Spectral Representations

**AI + Cyber Security Course Project**
Srividhya Venkataraghavan, Chaitra Lingaraju, Jawahar Chandrasekaran, Guru Selvam

---

## Overview

Binary classifier — **bonafide (genuine) vs. spoof (TTS/voice-conversion)** — trained on the
ASVspoof 2019 Logical Access (LA) dataset. Audio is converted to log-mel spectrograms and
passed through a CNN. We report EER, AUC, and accuracy, break results down by attack type,
and test robustness against adversarial perturbations.

## Results (CNN, mel spectrogram, 5k training subset)

| Split | EER | AUC | Balanced Acc |
|---|---|---|---|
| Dev (seen attacks A01–A06) | **1.46%** | **0.9991** | 98.60% |
| Eval (unseen attacks A07–A19) | **10.85%** | **0.9440** | 79.29% |

The generalization gap (dev → eval) is a key finding: the model learns spectral artifacts
specific to seen vocoders but partially transfers to unseen ones.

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
runs/cnn_mel/         trained model checkpoint + all output plots and metrics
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

## Full Pipeline (ASVspoof 2019 LA dataset)

Download `LA.zip` from [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336).

```bash
# Feature extraction (use --limit for a manageable subset)
python prepare_features.py --la_root path/to/LA --cache_dir cache \
    --limit train=5000 dev=2000 eval=5000 --workers 0

# Train
python train.py --cache_dir cache --feature mel --model cnn \
    --epochs 15 --batch_size 16 --out runs/cnn_mel --workers 0

# Evaluate
python evaluate.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --workers 0

# Interpretability
python interpret.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --workers 0

# Adversarial robustness
python adversarial.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --workers 0
```

> **Note:** Use `--workers 0` on Windows to avoid multiprocessing issues.

## Dataset

ASVspoof 2019 LA — hosted on Edinburgh DataShare (ODC-By license). Cite as:
> Todisco et al., "ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection," Interspeech 2019.

## Models

| Name | Description |
|---|---|
| `cnn` | 4-block plain CNN (main model) |
| `lcnn` | Light CNN with Max-Feature-Map activations (classic ASVspoof baseline) |
| `resnet18` | ImageNet-pretrained ResNet-18 (transfer learning) |
