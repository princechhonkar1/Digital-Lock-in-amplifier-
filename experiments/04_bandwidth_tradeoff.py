"""SNR improvement and settling time against cutoff and filter order."""
import argparse

import numpy as np

from lockin.config import Config
from lockin.filters import apply_lowpass, design_lowpass
from lockin.lockin import mix
from lockin.metrics import enbw_hz, settling_time, snr_db, theoretical_improvement_db
from lockin.plotting import line_figure
from lockin.results import save_figure, save_table
from lockin.signal_gen import add_noise, make_tone

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trials", type=int, default=10)
cfg = Config(trials=parser.parse_args().trials, duration=30.0, snr_db=-10)

clean = make_tone(cfg.fs, cfg.f0, cfg.duration, cfg.amplitude, cfg.phase_deg)
rows = []
for numtaps in (89, 133, 265):
    for cutoff in (0.5, 1, 2, 5, 10, 20, 50):
        lp = design_lowpass(cfg.fs, cutoff, numtaps, cfg.method)
        rng = np.random.default_rng(cfg.seed)  # same noise records for every filter
        powers = []
        for _ in range(cfg.trials):
            _, noise = add_noise(clean, cfg.amplitude, cfg.snr_db, rng)
            mx, my = mix(noise, cfg.fs, cfg.f0)  # linear system: noise analysed alone
            xf = apply_lowpass(mx, lp)[0]
            yf = apply_lowpass(my, lp)[0]
            powers.append(np.mean(xf**2) + np.mean(yf**2))
        output_snr = snr_db(cfg.amplitude**2 / 4, float(np.mean(powers)))
        rows.append({"numtaps": numtaps, "cutoff_hz": cutoff, "enbw_hz": enbw_hz(lp),
                     "measured_improvement_db": output_snr - cfg.snr_db,
                     "theory_improvement_db": theoretical_improvement_db(lp),
                     "settling_2pct_s": settling_time(lp, 0.02)})
        print(f"taps {numtaps} fc {cutoff:>4} Hz: measured "
              f"{rows[-1]['measured_improvement_db']:.2f} dB, theory "
              f"{rows[-1]['theory_improvement_db']:.2f} dB, settling "
              f"{rows[-1]['settling_2pct_s']:.3f} s")
save_table("04_bandwidth_tradeoff", rows, cfg.to_dict())


def pick(taps, key):
    return [r[key] for r in rows if r["numtaps"] == taps]


c = pick(133, "cutoff_hz")
save_figure("04_snr_improvement", line_figure(
    [("measured", c, pick(133, "measured_improvement_db")),
     ("theory", c, pick(133, "theory_improvement_db"))],
    "Cutoff (Hz)", "SNR improvement (dB)", "Noise rejection (133 taps, simulated)", logx=True))
save_figure("04_settling", line_figure(
    [(f"{n} taps", c, pick(n, "settling_2pct_s")) for n in (89, 133, 265)],
    "Cutoff (Hz)", "2% settling time (s)", "Response speed (calculated)", logx=True, logy=True))
