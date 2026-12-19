"""Inspect the clean and noisy test signal and the measured SNR."""
import numpy as np

from lockin.config import Config
from lockin.metrics import snr_db
from lockin.plotting import spectrum_figure, time_figure
from lockin.results import save_figure, save_table
from lockin.signal_gen import add_noise, make_tone, time_axis

cfg = Config()
clean = make_tone(cfg.fs, cfg.f0, cfg.duration, cfg.amplitude, cfg.phase_deg)
t = time_axis(cfg.fs, cfg.duration)
rows = []
for target in (20, 0, -10, -30):
    noisy, noise = add_noise(clean, cfg.amplitude, target, np.random.default_rng(cfg.seed))
    measured = snr_db(np.mean(clean**2), np.mean(noise**2))
    rows.append({"target_snr_db": target, "measured_snr_db": round(measured, 3)})
    save_figure(f"01_time_{target}dB", time_figure(t, clean, noisy, cfg.f0))
    save_figure(f"01_spectrum_{target}dB", spectrum_figure(noisy, cfg.fs, cfg.f0))
    print(f"target {target:>4} dB  measured {measured:8.3f} dB")
save_table("01_snr_check", rows, cfg.to_dict())
