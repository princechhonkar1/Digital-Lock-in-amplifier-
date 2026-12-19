"""Reusable figures. Every function returns a Matplotlib Figure.

Figure objects are created directly (no pyplot), which is safe inside Streamlit.
"""
import numpy as np
from matplotlib.figure import Figure

from .filters import LowPass, frequency_response


def line_figure(curves, xlabel: str, ylabel: str, title: str, logx: bool = False,
                logy: bool = False) -> Figure:
    """curves is a list of (label, x, y)."""
    fig = Figure(figsize=(8, 4.2), layout="constrained")
    ax = fig.subplots()
    for label, x, y in curves:
        ax.plot(x, y, label=label, linewidth=1.3, marker="o" if len(x) < 30 else None,
                markersize=3.5)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    if any(label for label, _, _ in curves):
        ax.legend()
    return fig


def time_figure(t, clean, noisy, f0: float, periods: int = 5) -> Figure:
    keep = t <= periods / f0
    return line_figure([("noisy", t[keep] * 1e3, noisy[keep]),
                        ("clean", t[keep] * 1e3, clean[keep])],
                       "Time (ms)", "Amplitude", "Time domain (first periods)")


def spectrum_figure(data, fs: float, f0: float, span: float = 500.0) -> Figure:
    """Hann-windowed amplitude spectrum around f0."""
    window = np.hanning(len(data))
    mag = 2 * np.abs(np.fft.rfft(data * window)) / window.sum()
    f = np.fft.rfftfreq(len(data), 1 / fs)
    keep = np.abs(f - f0) <= span
    return line_figure([("", f[keep], 20 * np.log10(mag[keep] + 1e-12))],
                       "Frequency (Hz)", "Amplitude (dB re 1)", "Spectrum near f0")


def response_figure(filters: dict[str, LowPass], fmax: float) -> Figure:
    f = np.linspace(0, fmax, 1500)
    curves = [(name, f, 20 * np.log10(frequency_response(lp, f) + 1e-12))
              for name, lp in filters.items()]
    fig = line_figure(curves, "Frequency (Hz)", "Magnitude (dB)", "Low-pass response")
    fig.axes[0].set_ylim(-100, 5)
    return fig
