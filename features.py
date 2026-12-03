"""Band-power features for motor imagery epochs.

Imagining a hand movement reduces power in the mu (8-13 Hz) and beta
(13-30 Hz) rhythms over the motor cortex on the opposite side of the brain
(event-related desynchronization). So per channel we take the log of the
average power in each band.
"""

import numpy as np

MU = (8.0, 13.0)
BETA = (13.0, 30.0)


def band_power(X, fs, band):
    """Mean spectral power in [lo, hi) Hz for every epoch and channel.

    X is (n_epochs, n_channels, n_samples). Each epoch is detrended (mean
    removed), Hann windowed, and its power spectrum taken with a real FFT.
    Returns (n_epochs, n_channels).
    """
    lo, hi = band
    n = X.shape[-1]
    X = X - X.mean(axis=-1, keepdims=True)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(X * win, axis=-1)) ** 2
    spec /= (win ** 2).sum() * fs
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    sel = (freqs >= lo) & (freqs < hi)
    if not sel.any():
        raise ValueError("band contains no FFT bins; epoch too short")
    return spec[..., sel].mean(axis=-1)


def log_band_features(X, fs, bands=(MU, BETA)):
    """Concatenate log10 band power for each band: (n_epochs, n_channels * n_bands)."""
    feats = [np.log10(band_power(X, fs, b) + 1e-12) for b in bands]
    return np.concatenate(feats, axis=1)
