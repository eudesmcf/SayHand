"""Shared acoustic feature extraction and DTW matching for SayHand wake word."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.fft import dct

SAMPLE_RATE = 16000
SAMPLES_DIR = Path.home() / ".sayhand" / "wake_samples"


def trim_silence(audio: np.ndarray, threshold: float = 0.015, pad_samples: int = 800) -> np.ndarray:
    """Trim leading and trailing silence while keeping a small padding."""
    if len(audio) == 0:
        return audio
    abs_a = np.abs(audio)
    peak = float(abs_a.max())
    eff_thresh = max(threshold, peak * 0.08)
    idx = np.where(abs_a >= eff_thresh)[0]
    if len(idx) == 0:
        return np.array([], dtype=np.float32)
    start = max(0, int(idx[0]) - pad_samples)
    end = min(len(audio), int(idx[-1]) + pad_samples)
    return audio[start:end].astype(np.float32)


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 24) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low_mel = hz_to_mel(80.0)
    high_mel = hz_to_mel(min(7600.0, sr / 2.0))
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


_FB_CACHE: np.ndarray | None = None


def extract_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute normalized MFCC features (shape: [frames, 13]) for DTW matching."""
    global _FB_CACHE
    if _FB_CACHE is None:
        _FB_CACHE = _mel_filterbank(512, sr, n_mels=24)

    # Pre-emphasis
    emphasized = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float32)
    win_len = int(0.025 * sr)  # 400
    hop_len = int(0.010 * sr)  # 160
    if len(emphasized) < win_len:
        return np.zeros((1, 13), dtype=np.float32)

    n_frames = 1 + (len(emphasized) - win_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, win_len)[::hop_len][:n_frames]
    window = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window, n=512))
    power = (mag ** 2) / 512.0
    mel_spec = np.log(np.maximum(power @ _FB_CACHE.T, 1e-8))
    mfcc = dct(mel_spec, type=2, axis=1, norm="ortho")[:, 1:14]

    # Utterance-level CMVN normalization for microphone/volume invariance
    mean = mfcc.mean(axis=0, keepdims=True)
    std = np.maximum(mfcc.std(axis=0, keepdims=True), 1e-6)
    normed = (mfcc - mean) / std
    norms = np.maximum(np.linalg.norm(normed, axis=1, keepdims=True), 1e-6)
    return (normed / norms).astype(np.float32)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Length-normalized cosine DTW distance (0 = identical, ~1 = unrelated)."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 1.0
    # Cosine distance matrix: 1 - dot(a, b)
    cost = 1.0 - np.clip(a @ b.T, -1.0, 1.0)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0
    band = max(abs(n - m) + 4, int(max(n, m) * 0.35))
    for i in range(1, n + 1):
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        for j in range(j_start, j_end + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))
