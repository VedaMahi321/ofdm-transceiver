"""Multipath channel with AWGN, carrier frequency offset and a timing offset."""
import numpy as np


def multipath_channel(x, snr_db, taps=None, cfo=0.0, n_fft=64, delay=0, rng=None, avg_gain=False):
    """y[n] = exp(j 2 pi cfo n / N) (h * x)[n] + w[n], preceded by `delay` noise samples.
    snr_db is per received sample. By default it is relative to the power after this
    particular channel; with avg_gain=True it is relative to the average channel gain
    (unit), so fading draws keep their power fluctuation (needed to reproduce Rayleigh BER)."""
    r = np.random.default_rng(rng)
    y = np.convolve(x, taps)[:x.size] if taps is not None else x.copy()
    y = y * np.exp(2j * np.pi * cfo * np.arange(y.size) / n_fft)
    y = np.r_[np.zeros(delay, complex), y, np.zeros(32, complex)]
    gain = 1.0 if (avg_gain or taps is None) else np.sum(np.abs(taps) ** 2)
    ps = np.mean(np.abs(x) ** 2) * gain
    n0 = ps / 10 ** (snr_db / 10)
    w = np.sqrt(n0 / 2) * (r.standard_normal(y.size) + 1j * r.standard_normal(y.size))
    return y + w, n0


def rayleigh_taps(n_taps, decay_db=3.0, rng=None):
    """Exponential power-delay profile, unit total power, independent Rayleigh taps."""
    r = np.random.default_rng(rng)
    pdp = 10 ** (-decay_db * np.arange(n_taps) / 10)
    pdp /= pdp.sum()
    return np.sqrt(pdp / 2) * (r.standard_normal(n_taps) + 1j * r.standard_normal(n_taps))
