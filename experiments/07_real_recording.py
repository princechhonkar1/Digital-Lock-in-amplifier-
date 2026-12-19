"""Analyse a real WAV recording. Run:
python experiments/07_real_recording.py data/recordings/raw/tone.wav
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from lockin.audio_io import load_wav
from lockin.filters import design_lowpass
from lockin.lockin import estimate_frequency_offset, lock_in
from lockin.plotting import line_figure, spectrum_figure
from lockin.results import ROOT, save_figure, save_table

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wav", type=Path)
parser.add_argument("--f0", type=float, default=1000.0)
parser.add_argument("--cutoff", type=float, default=2.0)
parser.add_argument("--channel", type=int)
parser.add_argument("--resample", action="store_true")
args = parser.parse_args()
if not args.wav.is_file():
    parser.error(f"File not found: {args.wav}")

audio = load_wav(args.wav, channel=args.channel, resample=args.resample)
print("\n".join(audio.notes))
if args.resample and any(n.startswith("Resampled") for n in audio.notes):
    out = ROOT / "data" / "recordings" / "processed" / f"{args.wav.stem}_48k.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out, audio.fs, audio.data.astype(np.float32))

lp = design_lowpass(audio.fs, args.cutoff)
first = lock_in(audio.data, lp, args.f0)
# Two devices never share a clock, so estimate the offset and re-run at that frequency.
offset = estimate_frequency_offset(first)
if abs(offset) > args.cutoff / 2:
    offset = 0.0
    print("Offset estimate unreliable; using nominal f0. Check --f0.")
result = lock_in(audio.data, lp, args.f0 + offset)
# Noise floor: same detector at nearby frequencies where no tone was played.
floor = float(np.median([lock_in(audio.data, lp, args.f0 + d).amplitude
                         for d in (-53, -37, -23, 23, 37, 53)]))
ratio_db = float(20 * np.log10(result.amplitude / max(floor, 1e-15)))
row = {"file": args.wav.name, "reference_hz": args.f0 + offset,
       "estimated_offset_hz": offset, "amplitude_full_scale": result.amplitude,
       "phase_deg_relative_to_file_start": result.phase_deg,
       "noise_floor_full_scale": floor, "tone_to_floor_db": ratio_db}
for key, value in row.items():
    print(f"{key}: {value}")
if ratio_db < 10:
    print("Warning: less than 10 dB above the floor; do not claim a detection.")
save_table(f"07_real_{args.wav.stem}", [row], {"cutoff_hz": args.cutoff, "f0": args.f0,
                                              "notes": audio.notes})
save_figure(f"07_{args.wav.stem}_amplitude", line_figure(
    [("", result.t, result.amplitude_trace)], "Time (s)", "Amplitude (full scale = 1)",
    "Recovered amplitude (real recording)"))
save_figure(f"07_{args.wav.stem}_spectrum", spectrum_figure(audio.data, audio.fs, args.f0))
