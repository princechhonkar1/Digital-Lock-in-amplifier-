"""Errors, SNR, bandwidth and settling-time calculations."""
import numpy as np

from .filters import LowPass


def wrap_phase_deg(angle):
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def amplitude_error_percent(estimate: float, truth: float) -> float:
    if truth <= 0:
        raise ValueError("True amplitude must be positive.")
    return 100.0 * (estimate - truth) / truth


def phase_error_deg(estimate: float, truth: float) -> float:
    return float(wrap_phase_deg(estimate - truth))


def snr_db(signal_power: float, noise_power: float) -> float:
    if signal_power <= 0 or noise_power <= 0:
        raise ValueError("Powers must be positive.")
    return float(10 * np.log10(signal_power / noise_power))


def enbw_hz(lp: LowPass) -> float:
    """One-sided equivalent noise bandwidth: fs*sum(h^2) / (2*sum(h)^2)."""
    h = lp.equivalent_impulse()
    return float(lp.fs * np.sum(h**2) / (2 * np.sum(h) ** 2))


def theoretical_improvement_db(lp: LowPass) -> float:
    """10*log10(B_in/B_out), B_in = fs/2 and B_out = 2*ENBW (both sides of f0).

    Holds for white noise, with output SNR = (A^2/4) / (var(noise_X) + var(noise_Y)).
    """
    return float(10 * np.log10((lp.fs / 2) / (2 * enbw_hz(lp))))


def settling_time(lp: LowPass, tolerance: float = 0.02) -> float:
    """Time after a step until the output enters and stays within +/-tolerance."""
    if not 0 < tolerance < 1:
        raise ValueError("Tolerance must be between 0 and 1.")
    h = lp.equivalent_impulse()
    step = np.cumsum(h) / np.sum(h)
    outside = np.flatnonzero(np.abs(step - 1) > tolerance)
    return float((outside[-1] + 1) / lp.fs) if outside.size else 0.0
