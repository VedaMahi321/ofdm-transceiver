import numpy as np
import pytest

from ofdm import OfdmParams, Transmitter, Receiver, qam_map, qam_demap, multipath_channel
from ofdm import ber_awgn_mqam, ber_rayleigh_qpsk
from ofdm.channel import rayleigh_taps


def run(p, snr_db, n_sym=40, taps=None, cfo=0.0, delay=37, seed=0, avg_gain=False, **kw):
    rng = np.random.default_rng(seed)
    tx = Transmitter(p, rng=seed)
    bits = rng.integers(0, 2, n_sym * p.data.size * p.bits_per_sym)
    y, n0 = multipath_channel(tx.frame(bits), snr_db, taps, cfo, p.n_fft, delay, rng=seed + 1,
                              avg_gain=avg_gain)
    Xh, (d, eps) = Receiver(tx).demodulate(y, n_sym, n0=n0, **kw)
    return np.mean(qam_demap(Xh, p.bits_per_sym) != bits), d, eps


@pytest.mark.parametrize("m", [2, 4, 6])
def test_qam_roundtrip_and_unit_power(m):
    b = np.random.default_rng(1).integers(0, 2, 6000 * m)
    s = qam_map(b, m)
    assert np.array_equal(qam_demap(s, m), b)
    assert np.mean(np.abs(s) ** 2) == pytest.approx(1, rel=0.02)


def test_sync_finds_timing_and_cfo():
    p = OfdmParams()
    _, d, eps = run(p, 20, cfo=0.31, delay=37)
    assert d == 37 + p.n_cp - 2                     # 2 samples inside the CP
    assert abs(eps - 0.31) < 0.02


def snr_for_ebn0(p, ebn0_db):
    # per-sample SNR = Eb/N0 * bits * (used/N) * N/(N+CP), with data fraction ignored
    # by measuring BER only on data, signal power counts all active tones
    return ebn0_db + 10 * np.log10(p.bits_per_sym) + 10 * np.log10(p.n_used / p.n_fft)


def known_h(p, taps=None):
    # window starts 2 samples inside the CP -> phase ramp exp(-j 2 pi k 2 / N)
    k = np.arange(p.n_fft)
    H = np.exp(-2j * np.pi * k * 2 / p.n_fft)
    if taps is not None:
        H = H * np.fft.fft(taps, p.n_fft)
    return H


@pytest.mark.parametrize("m,ebn0", [(2, 6), (4, 10), (6, 14)])
def test_awgn_ber_matches_theory_with_known_channel(m, ebn0):
    p = OfdmParams(bits_per_sym=m)
    ber, _, _ = run(p, snr_for_ebn0(p, ebn0), n_sym=600, seed=3, h_known=known_h(p),
                    start=37 + p.n_cp - 2, eps=0.0)   # genie: known timing, CFO and channel
    th = ber_awgn_mqam(ebn0, m)
    assert th / 1.3 < ber < th * 1.3


@pytest.mark.parametrize("m,ebn0", [(2, 6), (4, 10)])
def test_pilot_estimate_costs_under_3db(m, ebn0):
    p = OfdmParams(bits_per_sym=m)
    ber, _, _ = run(p, snr_for_ebn0(p, ebn0), n_sym=600, seed=3)
    assert ber_awgn_mqam(ebn0, m) < ber < ber_awgn_mqam(ebn0 - 3, m)


def test_multipath_with_pilots_beats_no_estimate():
    p = OfdmParams()
    taps = np.array([1, 0, 0.5j, 0, 0.25])
    taps = taps / np.linalg.norm(taps)
    ber, _, _ = run(p, 25, taps=taps, n_sym=100, cfo=0.12)
    assert ber < 1e-3


def test_rayleigh_ber_matches_theory():
    p = OfdmParams()
    ebn0 = 15
    bers = []
    for s in range(600):       # many channel draws: fading BER is set by rare deep fades
        h = rayleigh_taps(4, rng=s)
        bers.append(run(p, snr_for_ebn0(p, ebn0), n_sym=6, taps=h, seed=s,
                        h_known=known_h(p, h), start=37 + p.n_cp - 2, eps=0.0,
                        avg_gain=True)[0])
    th = ber_rayleigh_qpsk(ebn0)
    assert th / 1.5 < np.mean(bers) < th * 1.5
