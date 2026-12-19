"""Compare FIR responses for both design methods, several cutoffs and orders."""
import numpy as np

from lockin.config import METHODS, Config
from lockin.filters import design_lowpass, frequency_response
from lockin.metrics import enbw_hz, settling_time
from lockin.plotting import response_figure
from lockin.results import save_figure, save_table

cfg = Config()
rows = []
for cutoff in (0.5, 1, 5, 10, 50):
    for numtaps in (89, 133, 265):
        for method in METHODS:
            lp = design_lowpass(cfg.fs, cutoff, numtaps, method)
            stop = np.linspace(cutoff + 1.65 * lp.fs_low / numtaps, 8 * cutoff, 500)
            rows.append({
                "method": method, "cutoff_hz": cutoff, "numtaps": numtaps,
                "decimation": lp.decimation,
                "gain_at_cutoff_db": round(float(20 * np.log10(
                    frequency_response(lp, np.array([cutoff]))[0])), 2),
                "worst_stopband_db": round(float(20 * np.log10(
                    frequency_response(lp, stop).max())), 1),
                "enbw_hz": round(enbw_hz(lp), 4),
                "delay_s": round(lp.delay_seconds, 4),
                "settling_2pct_s": round(settling_time(lp), 4)})
save_table("02_filter_design", rows, cfg.to_dict())

save_figure("02_methods", response_figure(
    {m: design_lowpass(cfg.fs, 5, 133, m) for m in METHODS}, 30))
save_figure("02_orders", response_figure(
    {f"{n} taps": design_lowpass(cfg.fs, 5, n, "window") for n in (89, 133, 265, 529)}, 30))
save_figure("02_cutoffs", response_figure(
    {f"{c} Hz": design_lowpass(cfg.fs, c) for c in (0.5, 5, 50)}, 120))
for r in rows:
    if r["cutoff_hz"] == 5:
        print(r)
