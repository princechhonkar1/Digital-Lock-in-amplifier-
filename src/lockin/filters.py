"""FIR low-pass design (window method and Parks-McClellan) and the decimating cascade.

At fs = 48 kHz a 0.5 Hz filter would need about 300,000 taps in one stage, which
Parks-McClellan cannot design. So the mixer output first passes a Kaiser
anti-alias FIR and is decimated to fs_low, about 40 times the cutoff. The studied
filter (window or remez) then runs at fs_low. Both stages are linear phase FIR.
"""
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import METHODS

HAMMING_WIDTH = 3.3  # Hamming window transition width is about 3.3*fs/numtaps


@dataclass(frozen=True)
class LowPass:
    fs: float               # input rate, Hz
    decimation: int         # integer decimation factor M
    anti_alias: np.ndarray  # first-stage taps at fs
    taps: np.ndarray        # shaping-filter taps at fs/M
    cutoff: float
    method: str

    @property
    def fs_low(self) -> float:
        return self.fs / self.decimation

    @property
    def delay_seconds(self) -> float:
        """Constant group delay of both stages together."""
        return (len(self.anti_alias) - 1) / 2 / self.fs + (len(self.taps) - 1) / 2 / self.fs_low

    @property
    def support_samples(self) -> int:
        """Length, in input samples, of the combined impulse response."""
        return len(self.anti_alias) + (len(self.taps) - 1) * self.decimation

    def equivalent_impulse(self) -> np.ndarray:
        """Impulse response of the whole cascade, referred to the input rate."""
        stretched = np.zeros((len(self.taps) - 1) * self.decimation + 1)
        stretched[:: self.decimation] = self.taps
        return signal.fftconvolve(self.anti_alias, stretched)


def design_taps(fs: float, cutoff: float, numtaps: int, method: str) -> np.ndarray:
    """One linear-phase low-pass FIR with unity DC gain."""
    if method not in METHODS:
        raise ValueError(f"Filter method must be one of {METHODS}.")
    if not 0 < cutoff < fs / 2:
        raise ValueError(f"Cutoff must be between 0 and Nyquist ({fs / 2:g} Hz).")
    if numtaps < 3 or numtaps % 2 == 0:
        raise ValueError("numtaps must be an odd number of at least 3.")
    width = HAMMING_WIDTH * fs / numtaps
    if width >= 2 * cutoff or cutoff + width / 2 >= fs / 2:
        needed = int(np.ceil(HAMMING_WIDTH * fs / (2 * cutoff))) + 1
        raise ValueError(f"No usable transition band. Use at least {needed | 1} taps.")
    if method == "window":
        taps = signal.firwin(numtaps, cutoff, fs=fs, window="hamming")
    else:
        bands = [0, cutoff - width / 2, cutoff + width / 2, fs / 2]
        taps = signal.remez(numtaps, bands, [1, 0], fs=fs, maxiter=100)
    return taps / taps.sum()


def design_lowpass(fs: float, cutoff: float, numtaps: int = 133,
                   method: str = "window") -> LowPass:
    """Design the decimator and shaping filter for one cutoff."""
    if not 0 < cutoff < fs / 2:
        raise ValueError(f"Cutoff must be between 0 and Nyquist ({fs / 2:g} Hz).")
    decimation = max(1, int(fs // max(40 * cutoff, 20.0)))
    fs_low = fs / decimation
    if decimation == 1:
        anti_alias = np.array([1.0])
    else:
        # Pass 0..2*cutoff; stop everything that could alias back into that band.
        passband, stopband = 2 * cutoff, fs_low - 2 * cutoff
        n, beta = signal.kaiserord(80.0, (stopband - passband) / (fs / 2))
        anti_alias = signal.firwin(n | 1, (passband + stopband) / 2, fs=fs,
                                   window=("kaiser", beta))
    taps = design_taps(fs_low, cutoff, numtaps, method)
    return LowPass(fs, decimation, anti_alias, taps, cutoff, method)


def apply_lowpass(x: np.ndarray, lp: LowPass) -> tuple[np.ndarray, np.ndarray]:
    """Filter and decimate. Returns only fully settled samples.

    The returned times are delay-compensated: each is the input time at the
    centre of the filter window that produced the sample.
    """
    if len(x) < lp.support_samples:
        need = lp.support_samples / lp.fs
        raise ValueError(f"Signal too short: this filter needs at least {need:.2f} s.")
    m = lp.decimation
    stage1 = signal.upfirdn(lp.anti_alias, x, up=1, down=m)
    stage2 = signal.upfirdn(lp.taps, stage1)
    # Sample k of stage2 uses inputs from k*M - (support - 1) through k*M.
    first = int(np.ceil((lp.support_samples - 1) / m))
    last = (len(x) - 1) // m
    if last < first:
        raise ValueError("Signal too short to give one settled output sample.")
    k = np.arange(first, last + 1)
    return stage2[k], k * m / lp.fs - lp.delay_seconds


def frequency_response(lp: LowPass, freqs: np.ndarray) -> np.ndarray:
    """Magnitude of the whole cascade at the given frequencies (Hz)."""
    _, h1 = signal.freqz(lp.anti_alias, worN=freqs, fs=lp.fs)
    _, h2 = signal.freqz(lp.taps, worN=freqs, fs=lp.fs_low)
    return np.abs(h1 * h2)
