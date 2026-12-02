"""Gradio web demo for audio deepfake detection.

Usage:
    python app.py                                        # default: ResNet-18 checkpoint
    python app.py --ckpt runs/cnn_mel/best.pt
    python app.py --port 7861 --share
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predict import Detector


def analyze(audio_path, threshold, det):
    if audio_path is None:
        return "Upload or record audio first.", None, "{}"

    try:
        r = det.predict.__func__(det, audio_path) if False else det.predict(audio_path)
        # override threshold from slider
        thr = float(threshold)
        wav = r["wav"]
        score = r["score"]
        margin = score - thr
        verdict = "REAL (bonafide)" if margin >= 0 else "FAKE (spoof)"
        clarity = "clear" if abs(margin) > 3 else "borderline"

        # Markdown verdict
        emoji = "✅" if margin >= 0 else "🚨"
        md = (
            f"## {emoji} {verdict}\n\n"
            f"| | |\n|---|---|\n"
            f"| Score | `{score:.3f}` |\n"
            f"| Threshold | `{thr:.3f}` |\n"
            f"| Margin | `{margin:+.3f}` ({clarity}) |\n"
            f"| Duration | {r['duration_s']} s |\n"
            f"| Fake windows | {r['fake_windows']} / {r['windows']} |\n\n"
            f"---\n"
            f"⚠️ **Limitations:** trained on ASVspoof 2019 LA studio speech with "
            f"2019-era TTS/VC systems. Microphone/phone recordings and modern voice "
            f"clones are out of domain and are often misclassified."
        )

        # Figure
        fig = _make_figure(wav, r, thr)

        # Raw JSON (hide wav array)
        raw = {k: v for k, v in r.items() if k != "wav"}
        raw["threshold_used"] = round(thr, 3)
        raw["verdict"] = verdict

        return md, fig, json.dumps(raw, indent=2)

    except Exception as e:
        return f"**Error:** {e}", None, "{}"


def _make_figure(wav, r, thr):
    import librosa
    import librosa.display

    SR = 16000
    fig, (ax_spec, ax_bar) = plt.subplots(
        2, 1, figsize=(10, 6),
        gridspec_kw={"height_ratios": [3, 1]})

    # --- top: mel spectrogram (first 60 s, NOT cropped to 4 s) ---
    clip_60 = wav[:60 * SR]
    S = librosa.feature.melspectrogram(
        y=clip_60, sr=SR, n_fft=512, hop_length=160, n_mels=80)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(
        S_db, sr=SR, hop_length=160, x_axis="time", y_axis="mel",
        fmin=0, fmax=SR // 2, ax=ax_spec, cmap="magma")
    fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")
    ax_spec.set_title("Log-mel spectrogram (first 60 s)")

    # --- bottom: per-window score bars ---
    starts = r["window_starts_s"]
    scores = r["window_scores"]
    colors = ["tab:green" if s >= thr else "tab:red" for s in scores]
    ax_bar.bar(starts, scores, width=1.8, color=colors, align="edge", alpha=0.85)
    ax_bar.axhline(thr, color="black", linestyle="--", linewidth=1.2,
                   label=f"threshold = {thr:.2f}")
    ax_bar.set_xlabel("Window start (s)")
    ax_bar.set_ylabel("Score (logit)")
    ax_bar.set_title("Per-window scores  (green = REAL, red = FAKE)")
    ax_bar.legend(fontsize=9)

    fig.tight_layout()
    return fig


def build_ui(det):
    import gradio as gr

    default_thr = round(det.threshold, 3)

    with gr.Blocks(title="Audio Deepfake Detector") as demo:
        gr.Markdown(
            "# Audio Deepfake Detector\n"
            "Upload a file or record from your microphone, then click **Analyze**."
        )

        with gr.Row():
            audio_in = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Audio input")

        thr_slider = gr.Slider(
            minimum=-15, maximum=15,
            value=default_thr, step=0.1,
            label=f"Decision threshold  (default = {default_thr}, dev EER threshold)")

        btn = gr.Button("Analyze", variant="primary")

        verdict_out = gr.Markdown()
        fig_out     = gr.Plot(label="Spectrogram & window scores")
        with gr.Accordion("Raw result (JSON)", open=False):
            json_out = gr.Code(language="json")

        btn.click(
            fn=lambda path, thr: analyze(path, thr, det),
            inputs=[audio_in, thr_slider],
            outputs=[verdict_out, fig_out, json_out])

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",      default="runs/resnet18_mel/best.pt")
    ap.add_argument("--stats",     default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--share",     action="store_true")
    ap.add_argument("--port",      type=int, default=7860)
    a = ap.parse_args()

    det = Detector(a.ckpt, a.stats, a.threshold)
    print(f"Loaded {det.args['model']} from {a.ckpt}  "
          f"(threshold={det.threshold:.3f})")

    demo = build_ui(det)
    demo.launch(server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
