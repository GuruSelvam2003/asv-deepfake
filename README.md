# Audio Deepfake Detection Using CNNs on Spectral Representations

AI + Cyber Security Course Project
Srividhya Venkataraghavan, Chaitra Lingaraju, Jawahar Chandrasekaran, Guru Selvam

---

## Overview

Binary classifier — bonafide (genuine) vs. spoof (TTS/voice-conversion) — trained on the ASVspoof 2019 Logical Access (LA) dataset. Audio is converted to log-mel spectrograms and passed through a CNN. We report EER, AUC, and accuracy, break results down by attack type, analyze which frequency bands the model relies on, and test robustness against adversarial perturbations.

---

## Results

All runs use log-mel spectrograms and stratified subsets of ASVspoof 2019 LA (dev = 2,000 clips, eval = 5,000 clips). Training was done on a CPU laptop, so the training sets are subsets too (see the table).

| Model | Train clips | Dev EER | Eval EER | Eval AUC | Eval balanced acc. (threshold 0) |
|---|---|---|---|---|---|
| SpecCNN (4 conv blocks) | 5,000 | 1.46% | 10.85% | 0.944 | 79.3% |
| ResNet-18, ImageNet-pretrained | 3,000 | 0.28% | 6.20% | 0.981 | 92.2% |

ResNet-18 was trained on fewer clips than the CNN (3,000 vs 5,000) because of memory limits on CPU, which disadvantages it. It still outperforms the CNN on every metric, so transfer learning from ImageNet clearly helps.

### Generalization to unseen attacks

The eval set contains attacks A07–A19. A16 and A19 use the same synthesis algorithms as A04 and A06, which appear in training, so they behave like known attacks (CNN EER 1.6% and 5.1%). The other 11 are unseen. The hardest attacks are the same for both models:

| Attack | CNN EER | ResNet-18 EER |
|---|---|---|
| A17 | 45.2% | 15.9% |
| A18 | 10.4% | 18.4% |
| A08 | 2.6% | 9.3% |

A17 is a voice-conversion attack and is known as the hardest attack in ASVspoof 2019. Full per-attack numbers are in `runs/*/eval_per_attack_eer.csv`.

### Decision-threshold shift

The threshold that gives the EER on dev does not carry over to eval:

| Model | Dev EER threshold | Eval EER threshold | At the dev threshold on eval: genuine rejected | spoofs accepted |
|---|---|---|---|---|
| SpecCNN | 0.11 | 6.69 | 1.4% | 39.4% |
| ResNet-18 | −0.16 | 4.31 | 0.4% | 15.4% |

A deployed system has to fix its threshold in advance, so this is the number that matters in practice: with the CNN, about 40% of fakes from new attack types would get through. EER alone hides this. Transfer learning reduces the problem but does not remove it.

---

## Which frequency bands does the model use? (SpecCNN, `interpret.py --n 1000`)

Masking one band at a time (baseline EER on this 1,000-clip eval subset: 9.1%):

- Masking **5.6–8 kHz** raises EER the most (+6.2 points), and masking **0–344 Hz** is next (+5.5 points). The bands in between change EER by less than 3 points.
- Gradient saliency agrees: it peaks in the top mel bins (about 7.1–8 kHz), with a smaller peak below 200 Hz. In the top bins it is 2–3× higher for spoofed clips than genuine ones.
- No single band is enough on its own (band-only EER is 15–46%), so the model combines evidence across the spectrum.

The model relies mostly on the edges of the spectrum (very low and high frequencies), not the main speech range. This fits the idea that vocoders leave artifacts at high frequencies, but it is a correlation; we did not test the cause.

---

## Adversarial robustness (SpecCNN, `adversarial.py --n 500`)

White-box attacks on the spoofed clips only, in normalized spectrogram space, with the threshold fixed on clean data. Clean EER on this subset is 5.8% (5.6% of spoofs accepted).

| ε (L∞) | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| FGSM: spoofs accepted | 8.0% | 14.7% | 32.6% | 42.9% | 62.1% |
| PGD-10: spoofs accepted | 8.3% | 18.3% | 60.5% | 94.9% | 100% |

A small, targeted perturbation lets almost every fake through. Two caveats: these are spectrogram-domain attacks, so they are an upper bound (a real attacker must change the waveform and survive the phone channel), and the subset is small (about 50 genuine clips).

---

## Limitations

- Train, dev and eval are subsets of ASVspoof 2019 LA, not the full sets.
- The ResNet-18 training log was lost when the run was restarted with smaller settings, so `runs/resnet18_mel/` has the checkpoint and its evaluation but no training curve.
- The interpretability and adversarial analyses were run on the CNN only, on 1,000 and 500 eval clips.
- ASVspoof 2019 is studio-quality read speech with 2019-era synthesis systems, so results will not transfer directly to phone calls or modern voice clones.

---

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
runs/resnet18_mel/    ResNet-18 checkpoint + evaluation outputs
```

---

## Setup

```bash
pip install -r requirements.txt
```

### Reproduce the Smoke Test (no dataset needed)

```bash
python tools/make_dummy_data.py --out dummy_LA --n 300
python prepare_features.py --la_root dummy_LA --cache_dir cache_dummy --workers 0
python train.py --cache_dir cache_dummy --epochs 5 --out runs_dummy/cnn --workers 0
python evaluate.py --ckpt runs_dummy/cnn/best.pt --cache_dir cache_dummy --workers 0
```

> **Note:** The dummy-data smoke test verifies that the pipeline runs end-to-end. The frequency-band analysis on dummy data should not be interpreted as a real result because the synthetic clips differ in low-frequency content as well as the planted 5.5–7 kHz tone.

### Full Pipeline (ASVspoof 2019 LA dataset)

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
    --lr 3e-4 --epochs 10 --batch_size 8 --train_limit 3000 \
    --out runs/resnet18_mel --workers 0

# Evaluate all runs
python evaluate.py --ckpt runs/cnn_mel/best.pt     --cache_dir cache --workers 0
python evaluate.py --ckpt runs/resnet18_mel/best.pt --cache_dir cache --workers 0
python tools/collect_results.py --runs runs

# Interpretability (frequency-band analysis + gradient saliency)
python interpret.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --n 1000 --workers 0

# Adversarial robustness (FGSM / PGD)
python adversarial.py --ckpt runs/cnn_mel/best.pt --cache_dir cache --n 500 --workers 0
```

> **Windows note:** Always use `--workers 0` to avoid multiprocessing issues.

---

## Design Choices

| Choice | Rationale |
|---|---|
| 4 s fixed input, repeat-padding | Zero-padding lets the model exploit silence length as a shortcut. Repeating the signal avoids that artifact. |
| Mel vs. linear spectrogram | Mel compresses frequencies above ~4 kHz where many vocoder artifacts live. Comparing the two tests whether that compression hurts. |
| Class imbalance (~1 bonafide : 9 spoof) | Handled with `BCEWithLogitsLoss(pos_weight=n_spoof/n_bonafide)`. Report EER and balanced accuracy; plain accuracy is misleading. |
| Model selection on dev EER only | Eval is touched once per final model to avoid leakage. |
| Scores = logits, higher = bonafide | Follows the ASVspoof convention. Score files are in `{split}_scores.txt`. |
| Per-clip loudness normalization | Each clip is scaled to its peak amplitude before spectrogram extraction (`librosa.power_to_db(ref=np.max)`). Values more than 80 dB below the peak are treated as silence. This is a local normalization choice; all cached spectrograms in this repo use it, so do not mix them with spectrograms produced by a different normalization. |

---

## Models

| Name | Description |
|---|---|
| `cnn` | 4-block plain CNN (main model) |
| `lcnn` | Light CNN with Max-Feature-Map activations (classic ASVspoof baseline) |
| `resnet18` | ImageNet-pretrained ResNet-18 (transfer learning) |

---

## Try it on your own audio

**Command-line** (default: ResNet-18 checkpoint):

```bash
python predict.py my_voice.wav another.mp3
# use a specific checkpoint
python predict.py --ckpt runs/cnn_mel/best.pt clip.flac
```

**Gradio web demo:**

```bash
python app.py                              # opens http://127.0.0.1:7860
python app.py --ckpt runs/cnn_mel/best.pt --port 7861
```

Each run folder (`runs/*/`) contains a `stats_mel.npz` file with the normalization
statistics from the training set. If you use a checkpoint from a different run, copy
the matching `stats_<feature>.npz` into that folder, or pass `--stats path/to/stats.npz`.

> **Out-of-domain caveat:** this model was trained on ASVspoof 2019 LA — studio-quality
> read speech with TTS and voice-conversion systems from 2019. Microphone recordings,
> phone calls, and modern voice clones are out of domain and are frequently misclassified.
> Use the results as a research prototype, not a production detector.

---

## Dataset

ASVspoof 2019 LA — hosted on [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336) (ODC-By license). Cite as:

> Todisco et al., "ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection," Interspeech 2019.
