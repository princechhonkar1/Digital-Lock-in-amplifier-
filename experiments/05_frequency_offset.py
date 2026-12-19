"""Effect of a signal/reference frequency mismatch: beating and attenuation."""
import numpy as np

from lockin.config import Config
from lockin.filters import design_lowpass, frequency_response
from lockin.lockin import estimate_frequency_offset, lock_in
from lockin.plotting import line_figure
from lockin.results import save_figure, save_table
from lockin.signal_gen import make_tone

cfg = Config(duration=8.0)
lp = design_lowpass(cfg.fs, cfg.cutoff, cfg.numtaps, cfg.method)
rows, traces = [], []
for offset in (0, 0.25, 0.5, 1, 2, 5, 8, 10):
    data = make_tone(cfg.fs, cfg.f0 + offset, cfg.duration, cfg.amplitude, cfg.phase_deg)
    r = lock_in(data, lp, cfg.f0)  # noiseless, to isolate the mismatch
    rows.append({
        "offset_hz": offset,
        "magnitude_of_trace": float(r.amplitude_trace.mean()),
        "expected_magnitude": float(cfg.amplitude * frequency_response(lp, np.array([offset]))[0]),
        "amplitude_from_mean_xy": r.amplitude,
        "estimated_offset_hz": estimate_frequency_offset(r)})
    print(rows[-1])
    if offset in (0, 0.5, 2):
        traces.append((f"offset {offset} Hz", r.t, r.x))
save_table("05_frequency_offset", rows, cfg.to_dict())
save_figure("05_beating", line_figure(traces, "Time (s)", "In-phase output X",
                                      "Baseband beats at the difference frequency (simulated)"))
