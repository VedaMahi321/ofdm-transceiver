"""Closed-form bit error rates used to check the simulation."""
import numpy as np
from scipy.special import erfc


def qfunc(x):
    return 0.5 * erfc(x / np.sqrt(2))


def ber_awgn_mqam(ebn0_db, m_bits):
    """Gray-coded square M-QAM in AWGN (nearest-neighbour approximation, exact for QPSK)."""
    M = 2 ** m_bits
    g = 10 ** (np.asarray(ebn0_db) / 10)
    return 4 / m_bits * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * m_bits * g / (M - 1)))


def ber_rayleigh_qpsk(ebn0_db):
    """QPSK (Gray) per subcarrier on flat Rayleigh fading with perfect CSI."""
    g = 10 ** (np.asarray(ebn0_db) / 10)
    return 0.5 * (1 - np.sqrt(g / (1 + g)))
