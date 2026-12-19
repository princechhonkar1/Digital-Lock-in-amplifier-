"""Quadrature lock-in detector.

For x = A*sin(w0*t + phi):
    x*sin(w0*t) = (A/2)cos(phi) - (A/2)cos(2*w0*t + phi)
    x*cos(w0*t) = (A/2)sin(phi) + (A/2)sin(2*w0*t + phi)
The low-pass removes the 2*f0 terms, so X = (A/2)cos(phi), Y = (A/2)sin(phi),
A = 2*sqrt(X^2 + Y^2) and phi = atan2(Y, X).
"""
from dataclasses import dataclass

import numpy as np

from .filters import LowPass, apply_lowpass


@dataclass(frozen=True)
class LockInResult:
    t: np.ndarray      # delay-compensated time of each output sample, s
    x: np.ndarray      # in-phase output
    y: np.ndarray      # quadrature output
    amplitude: float   # from the time-averaged X and Y
    phase_deg: float   # in [-180, 180], relative to sin(2*pi*f_ref*t)

    @property
    def amplitude_trace(self) -> np.ndarray:
        return 2 * np.hypot(self.x, self.y)

    @property
    def phase_trace_deg(self) -> np.ndarray:
        return np.rad2deg(np.arctan2(self.y, self.x))


def mix(data: np.ndarray, fs: float, f_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Multiply by the sine and cosine references; t = 0 is the first sample."""
    angle = 2 * np.pi * f_ref * np.arange(len(data)) / fs
    return data * np.sin(angle), data * np.cos(angle)


def lock_in(data: np.ndarray, lp: LowPass, f_ref: float) -> LockInResult:
    """Recover amplitude and phase of the component of `data` at f_ref."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 1 or not np.all(np.isfinite(data)):
        raise ValueError("Input must be a one-dimensional array of finite numbers.")
    if not lp.cutoff < f_ref < lp.fs / 2:
        raise ValueError("Reference frequency must be above the cutoff and below fs/2.")
    mixed_x, mixed_y = mix(data, lp.fs, f_ref)
    x, t = apply_lowpass(mixed_x, lp)
    y, _ = apply_lowpass(mixed_y, lp)
    mean_x, mean_y = float(x.mean()), float(y.mean())
    return LockInResult(t, x, y, 2 * float(np.hypot(mean_x, mean_y)),
                        float(np.rad2deg(np.arctan2(mean_y, mean_x))))


def estimate_frequency_offset(result: LockInResult) -> float:
    """Signal minus reference frequency (Hz), from the slope of the unwrapped phase.

    Valid only if the offset is inside the passband and the SNR is high enough
    that the phase can be unwrapped.
    """   
    if len(result.t) < 3:
        raise ValueError("Need at least three output samples.")
    phase = np.unwrap(np.arctan2(result.y, result.x))
    return float(np.polyfit(result.t, phase, 1)[0] / (2 * np.pi))
