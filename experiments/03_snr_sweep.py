"""Monte Carlo amplitude and phase error against input SNR."""
import argparse

import numpy as np

from lockin.config import Config
from lockin.filters import design_lowpass
from lockin.lockin import lock_in
from lockin.metrics import amplitude_error_percent, phase_error_deg
from lockin.plotting import line_figure
from lockin.results import save_figure, save_table
from lockin.signal_gen import add_noise, make_tone

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trials", type=int, default=Config.trials)
cfg = Config(trials=parser.parse_args().trials)

lp = design_lowpass(cfg.fs, cfg.cutoff, cfg.numtaps, cfg.method)
clean = make_tone(cfg.fs, cfg.f0, cfg.duration, cfg.amplitude, cfg.phase_deg)
rng = np.random.default_rng(cfg.seed)
rows = []
for snr in range(20, -31, -5):
    amp, phase = [], []
    for _ in range(cfg.trials):
        noisy, _noise = add_noise(clean, cfg.amplitude, snr, rng)
        r = lock_in(noisy, lp, cfg.f0)
        amp.append(amplitude_error_percent(r.amplitude, cfg.amplitude))
        phase.append(phase_error_deg(r.phase_deg, cfg.phase_deg))
    rows.append({"snr_db": snr, "trials": cfg.trials,
                 "amp_rmse_pct": float(np.sqrt(np.mean(np.square(amp)))),
                 "amp_bias_pct": float(np.mean(amp)),
                 "phase_rmse_deg": float(np.sqrt(np.mean(np.square(phase))))})
    print(f"SNR {snr:>4} dB  amp RMSE {rows[-1]['amp_rmse_pct']:7.3f} %  "
          f"phase RMSE {rows[-1]['phase_rmse_deg']:7.3f} deg")
save_table("03_snr_sweep", rows, cfg.to_dict())
s = [r["snr_db"] for r in rows]
for key, label in (("amp_rmse_pct", "Amplitude RMSE (%)"), ("phase_rmse_deg", "Phase RMSE (deg)")):
    save_figure(f"03_{key}", line_figure([("", s, [r[key] for r in rows])], "Input SNR (dB)",
                                         label, f"{label} vs input SNR (simulated)", logy=True))
