# Software Lock-In Amplifier for Recovering Weak Signals in Noise

Quadrature digital lock-in with window and Parks-McClellan FIR low-pass filters,
Monte Carlo experiments, FFT and band-pass baselines, and a Streamlit app.
Needs Python 3.10+ (developed on 3.12).

## Setup (Windows PowerShell, from this folder)

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    python -m pytest -q
    streamlit run app.py

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, then the same commands.

`requirements.txt` installs this project in editable mode, so `import lockin` works.

## Experiments

    python experiments/01_signal_and_noise.py
    python experiments/02_filter_design.py
    python experiments/03_snr_sweep.py --trials 30
    python experiments/04_bandwidth_tradeoff.py --trials 10
    python experiments/05_frequency_offset.py
    python experiments/06_detector_comparison.py --trials 30
    python experiments/07_real_recording.py data/recordings/raw/tone.wav

Script 07 options: `--f0`, `--cutoff`, `--channel`, `--resample`.
Outputs go to `results/tables` (CSV + config JSON) and `results/figures` (PNG).

## Layout

`src/lockin` reusable code, `experiments` scripts, `tests` unit tests, `docs` theory,
references, report outline and demo script, `data` recordings, `reports` report figures.

## Common errors

- `No module named lockin`: activate the venv and run `pip install -r requirements.txt`.
- `Signal too short`: narrow cutoffs need longer records (0.5 Hz, 133 taps: over 5 s).
- `Sample rate is 44100 Hz`: record at 48 kHz or add `--resample`.
- `File has 2 channels`: add `--channel 0`.
