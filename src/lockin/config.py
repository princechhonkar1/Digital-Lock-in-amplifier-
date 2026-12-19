"""Defaults and validated experiment configuration."""
from dataclasses import asdict, dataclass

METHODS = ("window", "remez")


@dataclass(frozen=True)
class Config:
    fs: int = 48_000          # sampling rate, Hz
    f0: float = 1_000.0       # signal and reference frequency, Hz
    amplitude: float = 1.0    # peak amplitude, arbitrary linear units
    phase_deg: float = 30.0   # phase of A*sin(2*pi*f0*t + phase), degrees
    snr_db: float = -10.0     # signal power / total noise power over 0..fs/2
    duration: float = 4.0     # record length, s
    cutoff: float = 5.0       # lock-in low-pass cutoff (about -6 dB), Hz
    numtaps: int = 133        # FIR length (order + 1) at the decimated rate
    method: str = "window"    # "window" or "remez"
    seed: int = 2026
    trials: int = 30          # Monte Carlo trials

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError("Sampling rate must be positive.")
        if not 0 < self.f0 < self.fs / 2:
            raise ValueError(f"f0 must be between 0 and fs/2 = {self.fs / 2} Hz.")
        if self.amplitude <= 0 or self.duration <= 0 or self.trials < 1:
            raise ValueError("Amplitude, duration and trials must be positive.")
        if not 0 < self.cutoff < min(self.f0, self.fs / 2):
            raise ValueError("Cutoff must be above 0 and below both f0 and fs/2.")
        if self.method not in METHODS:
            raise ValueError(f"Filter method must be one of {METHODS}.")

    def to_dict(self) -> dict:
        return asdict(self)
