"""Sine tone generation and calibrated white Gaussian noise."""
import numpy as np


def time_axis(fs: float, duration: float) -> np.ndarray:
    n = int(round(fs * duration))
    if n < 1:
        raise ValueError("Signal must contain at least one sample.")
    return np.arange(n) / fs


def make_tone(fs: float, f0: float, duration: float, amplitude: float = 1.0,
              phase_deg: float = 0.0) -> np.ndarray:
    """A*sin(2*pi*f0*t + phase). Sine convention is used throughout the project."""
    return amplitude * np.sin(2 * np.pi * f0 * time_axis(fs, duration) + np.deg2rad(phase_deg))


def noise_std(amplitude: float, snr_db: float) -> float:
    """Noise standard deviation for a requested SNR. A sine has power A^2/2."""
    return float(np.sqrt(amplitude**2 / 2 / 10 ** (snr_db / 10)))


def add_noise(clean: np.ndarray, amplitude: float, snr_db: float,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (noisy, noise). The SNR is exact in expectation, not per record."""
    noise = rng.normal(0.0, noise_std(amplitude, snr_db), clean.size)
    return clean + noise, noise
