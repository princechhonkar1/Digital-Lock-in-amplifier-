"""Lock-in vs FFT peak vs band-pass on identical noisy records."""
import argparse

import numpy as np

from lockin.comparison import bandpass_estimate, fft_peak
from lockin.config import Config
from lockin.filters import design_lowpass
from lockin.lockin import lock_in
from lockin.metrics import phase_error_deg
from lockin.plotting import line_figure
from lockin.results import save_figure, save_table
from lockin.signal_gen import add_noise, make_tone

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trials", type=int, default=Config.trials)
cfg = Config(trials=parser.parse_args().trials)

lp = design_lowpass(cfg.fs, cfg.cutoff, cfg.numtaps, cfg.method)
clean = make_tone(cfg.fs, cfg.f0, cfg.duration, cfg.amplitude, cfg.phase_deg)
rng = np.random.default_rng(cfg.seed)
detectors = {"lock-in": lambda d: lock_in(d, lp, cfg.f0),
             "fft": lambda d: fft_peak(d, cfg.fs, cfg.f0, search_hz=5),
             "band-pass": lambda d: bandpass_estimate(d, cfg.fs, cfg.f0, bandwidth=20)}
rows = []
for snr in range(20, -41, -5):
    errors = {name: ([], []) for name in detectors}
    for _ in range(cfg.trials):
        noisy, _noise = add_noise(clean, cfg.amplitude, snr, rng)
        for name, detect in detectors.items():
            est = detect(noisy)
            errors[name][0].append(100 * (est.amplitude / cfg.amplitude - 1))
            errors[name][1].append(phase_error_deg(est.phase_deg, cfg.phase_deg))
    for name, (amp, phase) in errors.items():
        ok = (np.abs(amp) < 20) & (np.abs(phase) < 15)
        rows.append({"snr_db": snr, "method": name, "trials": cfg.trials,
                     "amp_rmse_pct": float(np.sqrt(np.mean(np.square(amp)))),
                     "phase_rmse_deg": float(np.sqrt(np.mean(np.square(phase)))),
                     "success_rate": float(ok.mean())})
    print(snr, "dB  " + "  ".join(
        f"{r['method']}: {r['amp_rmse_pct']:.1f}% / {r['phase_rmse_deg']:.1f} deg"
        for r in rows[-3:]))
save_table("06_comparison", rows, cfg.to_dict())
for key, label, log in (("amp_rmse_pct", "Amplitude RMSE (%)", True),
                        ("phase_rmse_deg", "Phase RMSE (deg)", True),
                        ("success_rate", "Success rate (amp<20%, phase<15 deg)", False)):
    curves = [(n, [r["snr_db"] for r in rows if r["method"] == n],
               [r[key] for r in rows if r["method"] == n]) for n in detectors]
    save_figure(f"06_{key}", line_figure(curves, "Input SNR (dB)", label,
                                         "Detector comparison (simulated)", logy=log))
