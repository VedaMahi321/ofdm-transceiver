"""BER vs Eb/N0: simulation against theory, plus the sync metric and a constellation."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from ofdm import OfdmParams, Transmitter, Receiver, multipath_channel, ber_awgn_mqam, ber_rayleigh_qpsk
from ofdm.channel import rayleigh_taps
from test_ofdm import run, snr_for_ebn0, known_h

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
eb = np.arange(0, 21, 2)
for m, col in ((2, "C0"), (4, "C1"), (6, "C2")):
    p = OfdmParams(bits_per_sym=m)
    sim = [run(p, snr_for_ebn0(p, e), n_sym=300, seed=int(e), h_known=known_h(p), start=51, eps=0.0)[0]
           for e in eb]
    pil = [run(p, snr_for_ebn0(p, e), n_sym=300, seed=int(e))[0] for e in eb]
    ax[0].semilogy(eb, ber_awgn_mqam(eb, m), "-", color=col, label=f"{2**m}-QAM theory")
    ax[0].semilogy(eb, np.maximum(sim, 1e-6), "o", color=col, mfc="none", label=f"{2**m}-QAM, known channel")
    ax[0].semilogy(eb, np.maximum(pil, 1e-6), "x", color=col, label=f"{2**m}-QAM, sync + pilots")
p = OfdmParams()
ebr = np.arange(0, 26, 5)
ray = [np.mean([run(p, snr_for_ebn0(p, e), n_sym=4, taps=(h := rayleigh_taps(4, rng=s)), seed=s,
                    h_known=known_h(p, h), start=51, eps=0.0, avg_gain=True)[0] for s in range(300)])
       for e in ebr]
ax[0].semilogy(ebr, ber_rayleigh_qpsk(ebr), "k--", label="QPSK Rayleigh theory")
ax[0].semilogy(ebr, ray, "ks", mfc="none", label="QPSK Rayleigh, 4-tap channel")
ax[0].set_ylim(1e-5, 1); ax[0].set_xlabel("Eb/N0 (dB)"); ax[0].set_ylabel("BER")
ax[0].grid(True, which="both", alpha=.3); ax[0].legend(fontsize=6.5); ax[0].set_title("Bit error rate")

tx = Transmitter(p)
bits = np.random.default_rng(0).integers(0, 2, 20 * p.data.size * 2)
y, n0 = multipath_channel(tx.frame(bits), 15, None, 0.31, 64, 37, rng=1)
rx = Receiver(tx); M, _ = rx.timing_metric(y)
ax[1].plot(M[:400]); ax[1].axvline(37 + p.n_cp, color="r", ls="--", label="true useful start")
ax[1].set_xlabel("sample"); ax[1].set_ylabel("M(d)"); ax[1].legend(); ax[1].set_title("Schmidl-Cox timing metric (CFO 0.31)")

p16 = OfdmParams(bits_per_sym=4)
taps = np.array([1, 0, .5j, 0, .25]); taps /= np.linalg.norm(taps)
tx16 = Transmitter(p16); b16 = np.random.default_rng(2).integers(0, 2, 30 * p16.data.size * 4)
y, n0 = multipath_channel(tx16.frame(b16), 25, taps, 0.12, 64, 37, rng=3)
Xh, _ = Receiver(tx16).demodulate(y, 30, n0=n0, equaliser="mmse")
ax[2].plot(Xh.real, Xh.imag, ".", ms=2); ax[2].set_aspect("equal"); ax[2].grid(alpha=.3)
ax[2].set_title("16-QAM after sync, pilots, MMSE\n(multipath, CFO 0.12, 25 dB)")
plt.tight_layout(); plt.savefig(ROOT / "figures" / "ofdm.png", dpi=120)
print("saved")
