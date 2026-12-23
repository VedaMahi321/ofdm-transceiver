# OFDM transceiver

[![tests](https://github.com/VedaMahi321/ofdm-transceiver/actions/workflows/tests.yml/badge.svg)](https://github.com/VedaMahi321/ofdm-transceiver/actions/workflows/tests.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416845.svg)](https://doi.org/10.5281/zenodo.25416845)

A complete OFDM link in Python: transmitter, multipath channel with frequency offset,
and a receiver that finds the frame, corrects the offset, estimates the channel from
pilots and equalises. Bit error rates are checked against closed-form theory.

![results](figures/ofdm.png)


## Install

```
pip install git+https://github.com/VedaMahi321/ofdm-transceiver
```

Then `import ofdm`. To run the tests from a clone: `pip install -e .[test]` and `python -m pytest`.

## Receiver chain ([ofdm/modem.py](ofdm/modem.py))

1. **Frame detection and coarse timing**: Schmidl-Cox metric M(d) = |P(d)|^2 / R(d)^2 on a preamble whose two halves repeat; first crossing of 0.7, then the plateau.
2. **Carrier frequency offset**: eps = angle(P) / pi subcarrier spacings, removed before the FFT.
3. **Fine timing**: cross-correlation with the known preamble; the FFT window starts 2 samples inside the cyclic prefix.
4. **Channel estimate**: least squares on comb pilots, with the timing-induced phase slope removed before interpolation and restored after.
5. **Equalisation**: zero forcing or MMSE, then Gray-coded QPSK / 16-QAM / 64-QAM demapping.

Parameters: 64-point FFT, 16-sample CP, 52 active subcarriers, pilot on every 4th (802.11a-like numerology, not a standard implementation).

## What the tests show ([tests/test_ofdm.py](tests/test_ofdm.py))

| Test | Result checked |
|---|---|
| QAM mapping | bit-exact round trip and unit average power for 4/16/64-QAM |
| Synchronisation | exact timing and CFO within 0.02 subcarrier for a 0.31 offset |
| AWGN, known channel | BER within 30% of theory for 4, 16 and 64-QAM |
| AWGN, pilot estimate | loss below 3 dB against theory |
| Multipath + CFO | BER below 1e-3 at 25 dB through a 5-tap channel |
| Rayleigh fading | QPSK BER within 50% of 0.5 (1 - sqrt(g / (1 + g))) over 600 channel draws |

Two things that came up while testing, kept in the code comments: the global maximum of the
Schmidl-Cox metric is not a safe frame detector under fading (the ratio can exceed 1 inside
data symbols), and setting the noise level from each draw's own channel power hides the
power fluctuation that makes Rayleigh fading harsh.

## Run

```
pip install -r requirements.txt
python -m pytest -q
python examples/ber_curves.py
```

## References

- T. M. Schmidl, D. C. Cox, "Robust frequency and timing synchronization for OFDM," *IEEE Trans. Commun.*, 45(12), 1997.
- J.-J. van de Beek et al., "On channel estimation in OFDM systems," *Proc. IEEE VTC*, 1995.
- J. G. Proakis, M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.

MIT licence.

## Independent MATLAB check

[matlab/check_ofdm.m](matlab/check_ofdm.m) re-implements the main results in base MATLAB with no toolboxes
(`cd matlab; check_ofdm`), and CI runs it as a second job: Gray QAM round trip and unit power; CP-OFDM BER with a
known channel against the closed form (local run: 2.24e-3 vs 2.39e-3 for QPSK at 6 dB, 1.75e-3 vs 1.75e-3 for 16-QAM
at 10 dB, 2.15e-3 vs 2.15e-3 for 64-QAM at 14 dB); Schmidl-Cox timing plateau over the cyclic prefix and fractional
CFO (0.305 for a true 0.31); and QPSK over 4-tap Rayleigh multipath with perfect CSI (7.2e-3 vs 7.7e-3 at 15 dB).
