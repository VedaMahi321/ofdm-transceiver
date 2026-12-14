"""OFDM transmitter and receiver.

Frame = [preamble | data symbols].  Preamble: one OFDM symbol carrying a
known sequence on even subcarriers only, so its time samples repeat twice
(two halves of length N/2), as in Schmidl and Cox (1997).

Receiver chain:
  1. Timing metric  M(d) = |P(d)|^2 / R(d)^2  (searched only where R is at least 20% of its max),
       P(d) = sum_{m=0}^{N/2-1} r*[d+m] r[d+m+N/2],  R(d) = sum |r[d+m+N/2]|^2
     plateau over the cyclic prefix gives coarse timing; fine timing from cross-correlation
     with the known preamble; the FFT window starts 2 samples inside the CP.
  2. Fractional CFO  eps = angle(P(d)) / pi   (in subcarrier spacings, |eps| < 1)
  3. Remove CFO, drop CP, FFT.
  4. Channel estimate on comb pilots (LS: H = Y/X). The common phase slope across
     frequency (from the timing offset) is estimated, removed, the rest linearly
     interpolated, and the slope restored.
  5. Equalise: zero forcing  X^ = Y/H,  or MMSE  X^ = H* Y / (|H|^2 + N0).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class OfdmParams:
    n_fft: int = 64
    n_cp: int = 16
    n_used: int = 52           # active subcarriers (DC and edges unused)
    pilot_step: int = 4        # comb pilot every 4th active subcarrier
    bits_per_sym: int = 2      # 2 = QPSK, 4 = 16QAM, 6 = 64QAM

    @property
    def active(self):
        half = self.n_used // 2
        return np.r_[np.arange(1, half + 1), np.arange(self.n_fft - half, self.n_fft)]

    @property
    def pilots(self):
        return self.active[::self.pilot_step]

    @property
    def data(self):
        return np.setdiff1d(self.active, self.pilots)


def _gray(n):
    return n ^ (n >> 1)


def qam_map(bits, m_bits):
    """Gray-coded square QAM, unit average power."""
    k = m_bits // 2
    b = bits.reshape(-1, m_bits)
    L = 2 ** k
    w = 2 ** np.arange(k - 1, -1, -1)
    i_idx = b[:, :k] @ w
    q_idx = b[:, k:] @ w
    inv = np.argsort(_gray(np.arange(L)))
    lev = 2 * inv - (L - 1)
    scale = np.sqrt(2 * (L ** 2 - 1) / 3)
    return (lev[i_idx] + 1j * lev[q_idx]) / scale


def qam_demap(sym, m_bits):
    k = m_bits // 2
    L = 2 ** k
    scale = np.sqrt(2 * (L ** 2 - 1) / 3)
    def axis(v):
        idx = np.clip(np.round((v * scale + (L - 1)) / 2), 0, L - 1).astype(int)
        g = _gray(idx)
        return ((g[:, None] >> np.arange(k - 1, -1, -1)) & 1)
    return np.hstack([axis(sym.real), axis(sym.imag)]).ravel()


class Transmitter:
    def __init__(self, p: OfdmParams, rng=0):
        self.p = p
        r = np.random.default_rng(rng)
        X = np.zeros(p.n_fft, complex)
        even = p.active[p.active % 2 == 0]
        X[even] = np.sqrt(2) * np.exp(1j * np.pi / 2 * r.integers(0, 4, even.size))
        self.pre_freq = X
        self.pilot_val = (1 - 2 * r.integers(0, 2, p.pilots.size)).astype(complex)

    def symbol(self, Xf):
        x = np.fft.ifft(Xf) * np.sqrt(self.p.n_fft)
        return np.r_[x[-self.p.n_cp:], x]

    def frame(self, bits):
        p = self.p
        nb = p.data.size * p.bits_per_sym
        syms = qam_map(bits, p.bits_per_sym).reshape(-1, p.data.size)
        out = [self.symbol(self.pre_freq)]
        for s in syms:
            X = np.zeros(p.n_fft, complex)
            X[p.data] = s
            X[p.pilots] = self.pilot_val
            out.append(self.symbol(X))
        assert bits.size % nb == 0
        return np.concatenate(out)


class Receiver:
    def __init__(self, tx: Transmitter):
        self.tx, self.p = tx, tx.p

    def timing_metric(self, r):
        h = self.p.n_fft // 2
        n = r.size - 2 * h
        prod = np.conj(r[:-h]) * r[h:]
        P = np.convolve(prod, np.ones(h), "valid")[:n]
        Rr = np.convolve(np.abs(r[h:]) ** 2, np.ones(h), "valid")[:n]
        M = np.abs(P) ** 2 / np.maximum(Rr, 1e-12) ** 2
        M[Rr < 0.2 * Rr.max()] = 0      # ignore noise-only regions (ratio is unstable there)
        return M, P

    def sync(self, r):
        """Coarse timing and CFO from Schmidl-Cox, then fine timing by
        cross-correlating with the known preamble after CFO removal."""
        p = self.p
        M, P = self.timing_metric(r)
        # frame detection: first crossing of 0.7, then the plateau within one symbol
        # (the global maximum is unreliable: in fading the ratio can exceed 1 inside data)
        first = int(np.argmax(M > 0.7))
        win = M[first:first + p.n_fft]
        above = first + np.nonzero(win > 0.9 * win.max())[0]
        mid = int(round((above[0] + above[-1]) / 2))
        eps = np.angle(P[mid]) / np.pi
        ref = np.fft.ifft(self.tx.pre_freq) * np.sqrt(p.n_fft)
        rc = r * np.exp(-2j * np.pi * eps * np.arange(r.size) / p.n_fft)
        lo, hi = max(0, mid - p.n_cp), min(r.size - p.n_fft, mid + 2 * p.n_cp)
        c = np.array([abs(np.vdot(ref, rc[k:k + p.n_fft])) for k in range(lo, hi)])
        # the preamble repeats every N/2, so take the earliest of the two strong peaks
        strong = np.nonzero(c > 0.8 * c.max())[0]
        d = lo + int(strong[0])
        return d - 2, eps          # 2 samples into the CP as a safety margin

    def demodulate(self, r, n_sym, n0=None, equaliser="zf", use_pilots=True, start=None, eps=None,
                   h_known=None):
        p = self.p
        if start is None or eps is None:
            start, eps = self.sync(r)
        # d is the start of the useful part of the preamble; frame starts n_cp earlier
        k = np.arange(r.size)
        r = r * np.exp(-2j * np.pi * eps * k / p.n_fft)
        s0 = start
        L = p.n_fft + p.n_cp
        def fft_at(i):
            seg = r[s0 + i * L: s0 + i * L + p.n_fft]
            return np.fft.fft(seg) / np.sqrt(p.n_fft)
        Y0 = fft_at(0)
        even = p.active[p.active % 2 == 0]
        H_pre = np.zeros(p.n_fft, complex)
        H_pre[even] = Y0[even] / self.tx.pre_freq[even]
        act = p.active
        order = np.argsort(np.where(act > p.n_fft // 2, act - p.n_fft, act))
        f_act = np.where(act > p.n_fft // 2, act - p.n_fft, act)[order]
        def interp(idx, vals):
            """Interpolate pilot estimates across frequency. A timing offset puts a
            linear phase slope on H; estimate it from neighbouring pilots, remove it,
            interpolate the smoother remainder, then put it back."""
            f = np.where(idx > p.n_fft // 2, idx - p.n_fft, idx)
            o = np.argsort(f)
            f, v = f[o], vals[o]
            df = np.diff(f)
            slope = np.angle(np.sum(v[1:] * np.conj(v[:-1]) * (df == df.min()))) / df.min()
            v = v * np.exp(-1j * slope * f)
            Hs = np.interp(f_act, f, v.real) + 1j * np.interp(f_act, f, v.imag)
            H = np.zeros(p.n_fft, complex)
            H[act[order]] = Hs * np.exp(1j * slope * f_act)
            return H
        H_base = interp(even, H_pre[even])
        out = []
        for i in range(1, n_sym + 1):
            Y = fft_at(i)
            if h_known is not None:
                H = h_known
            elif use_pilots:
                H = interp(p.pilots, Y[p.pilots] / self.tx.pilot_val)
                # residual common phase from pilots corrects leftover CFO
            else:
                H = H_base
            Hd, Yd = H[p.data], Y[p.data]
            if equaliser == "mmse" and n0 is not None:
                Xh = np.conj(Hd) * Yd / (np.abs(Hd) ** 2 + n0)
            else:
                Xh = Yd / Hd
            out.append(Xh)
        return np.concatenate(out), (start, eps)
