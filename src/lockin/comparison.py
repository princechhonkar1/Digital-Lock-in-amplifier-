"""Baseline detectors: FFT peak estimation and band-pass filtering."""
from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class Estimate:
    amplitude: float
    phase_deg: float   # sine convention, t = 0 at the first sample
    frequency: float   # Hz


def fft_peak(data: np.ndarray, fs: float, f0: float, search_hz: float = 5.0) -> Estimate:
    """Hann-windowed FFT peak within f0 +/- search_hz.

    The frequency is refined by parabolic interpolation, then the windowed DFT
    is evaluated there. At very low SNR the peak may be noise.
    """
    n = len(data)
    if n < 16:
        raise ValueError("FFT method needs at least 16 samples.")
    window = signal.windows.hann(n, sym=False)
    nfft = 2 ** int(np.ceil(np.log2(n)) + 1)
    mag = np.abs(np.fft.rfft(data * window, nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    band = np.flatnonzero(np.abs(freqs - f0) <= search_hz)
    band = band[(band > 0) & (band < len(mag) - 1)]
    if band.size == 0:
        raise ValueError("No FFT bins in the search range; widen search_hz.")
    k = band[np.argmax(mag[band])]
    a, b, c = np.log(mag[k - 1 : k + 2] + 1e-300)
    denom = a - 2 * b + c
    shift = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5)) if denom != 0 else 0.0
    freq = (k + shift) * fs / nfft
    dft = np.sum(data * window * np.exp(-2j * np.pi * freq * np.arange(n) / fs))
    # +90 degrees converts the DFT's cosine reference to the sine convention.
    phase = (np.rad2deg(np.angle(dft)) + 90 + 180) % 360 - 180
    return Estimate(float(2 * abs(dft) / window.sum()), float(phase), float(freq))


def bandpass_filter(data: np.ndarray, fs: float, f0: float,
                    bandwidth: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Linear-phase FIR band-pass. Returns settled output and delay-compensated times."""
    if not 0 < bandwidth / 2 < f0 < fs / 2 - bandwidth / 2:
        raise ValueError("Band-pass edges must lie between 0 and fs/2.")
    numtaps = int(np.ceil(3.3 * fs / bandwidth)) | 1
    if len(data) < numtaps + int(fs / f0) * 4:
        raise ValueError(f"Band-pass method needs more than {numtaps / fs:.2f} s of data.")
    taps = signal.firwin(numtaps, [f0 - bandwidth / 2, f0 + bandwidth / 2],
                         pass_zero=False, fs=fs)
    out = signal.fftconvolve(data, taps, mode="valid")
    t = (np.arange(len(out)) + (numtaps - 1) / 2) / fs
    return out, t


def bandpass_estimate(data: np.ndarray, fs: float, f0: float,
                      bandwidth: float = 20.0) -> Estimate:
    """Amplitude from RMS; phase from rising zero crossings (circular mean).

    RMS includes the noise that passes the filter, so amplitude is biased high.
    """
    out, t = bandpass_filter(data, fs, f0, bandwidth)
    i = np.flatnonzero((out[:-1] < 0) & (out[1:] >= 0))
    if i.size == 0:
        raise ValueError("No zero crossings found.")
    crossing = t[i] + (-out[i] / (out[i + 1] - out[i])) / fs
    # sin(2*pi*f0*tc + phi) = 0 rising  =>  phi = -2*pi*f0*tc
    phase = np.rad2deg(np.angle(np.mean(np.exp(-2j * np.pi * f0 * crossing))))
    return Estimate(float(np.sqrt(2 * np.mean(out**2))), float(phase), float(f0))
