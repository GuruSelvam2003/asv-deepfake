"""Audio loading and log-spectrogram extraction.

All spectrograms are fixed-length: 4 s at 16 kHz -> 64000 samples -> 400 frames (10 ms hop).
"""
import numpy as np

SR = 16000       # sample rate (Hz)
HOP = 160        # hop length in samples  (160/16000 = 10 ms)
N_FFT = 512      # FFT window size
N_MELS = 80      # mel filter banks
_MAX_SAMP = 4 * SR  # 64000 samples = 4 seconds
_N_FRAMES = 400     # _MAX_SAMP // HOP


def load_audio(path):
    """Load a mono audio file at SR=16000 Hz. Returns float32 numpy array."""
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)      # stereo -> mono
    if sr != SR:
        # resample if needed (requires resampy or soxr)
        try:
            import resampy
            wav = resampy.resample(wav, sr, SR)
        except ImportError:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav


def fix_length(wav):
    """Pad (by repetition) or trim to exactly 4 s."""
    if len(wav) == 0:
        wav = np.zeros(_MAX_SAMP, dtype=np.float32)
    if len(wav) < _MAX_SAMP:
        reps = _MAX_SAMP // len(wav) + 1
        wav = np.tile(wav, reps)
    return wav[:_MAX_SAMP].astype(np.float32)


def n_frames():
    """Fixed number of time frames."""
    return _N_FRAMES


def n_freq_bins(feature):
    """Number of frequency bins for the given feature type."""
    if feature == "mel":
        return N_MELS
    return N_FFT // 2 + 1   # 257 for N_FFT=512


def extract(wav, feature):
    """Return log-spectrogram of shape (n_freq_bins, n_frames) as float32."""
    import librosa
    nf = n_frames()
    if feature == "mel":
        S = librosa.feature.melspectrogram(
            y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
        log_S = librosa.power_to_db(S, ref=np.max)
    else:
        S = np.abs(librosa.stft(wav, n_fft=N_FFT, hop_length=HOP, center=True)) ** 2
        log_S = librosa.power_to_db(S, ref=np.max)
    # Ensure exactly (n_freq_bins, n_frames)
    if log_S.shape[1] > nf:
        log_S = log_S[:, :nf]
    elif log_S.shape[1] < nf:
        log_S = np.pad(log_S, ((0, 0), (0, nf - log_S.shape[1])),
                       constant_values=log_S.min())
    return log_S.astype(np.float32)


def bin_frequencies(feature):
    """Center frequency (Hz) of each bin."""
    import librosa
    if feature == "mel":
        return librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=SR // 2)
    return librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
