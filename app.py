"""Streamlit app. All DSP is imported from src/lockin; none is duplicated here."""
import numpy as np
import streamlit as st

from lockin.audio_io import load_wav
from lockin.comparison import bandpass_estimate, fft_peak
from lockin.config import METHODS, Config
from lockin.filters import apply_lowpass, design_lowpass
from lockin.lockin import estimate_frequency_offset, lock_in, mix
from lockin.metrics import (enbw_hz, phase_error_deg, settling_time, snr_db,
                            theoretical_improvement_db)
from lockin.plotting import line_figure, response_figure, spectrum_figure, time_figure
from lockin.signal_gen import add_noise, make_tone, time_axis

st.set_page_config(page_title="Software Lock-In Amplifier", layout="wide")
st.title("Software Lock-In Amplifier")
st.write("Recovers the amplitude and phase of a weak tone at a known frequency.")
with st.expander("Theory in brief"):
    st.latex(r"X=\mathrm{LPF}\{x\sin\omega_0t\},\quad Y=\mathrm{LPF}\{x\cos\omega_0t\}")
    st.latex(r"A=2\sqrt{X^2+Y^2},\qquad \varphi=\mathrm{atan2}(Y,X)")
    st.write("Mixing moves the wanted tone to 0 Hz. A narrow low-pass keeps it and removes "
             "most noise. Narrower means less noise but slower response.")

side = st.sidebar
mode = side.radio("Input", ["Synthetic", "WAV file"])
f0 = side.number_input("Reference frequency (Hz)", 100.0, 20_000.0, 1000.0)
cutoff = side.select_slider("Low-pass cutoff (Hz)", [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0], 5.0)
numtaps = side.select_slider("Filter order (taps - 1)", [88, 132, 264, 528], 132) + 1
method = side.selectbox("Filter design", METHODS)

try:
    fs = Config.fs
    lp = design_lowpass(fs, cutoff, numtaps, method)
    clean = None
    if mode == "Synthetic":
        amplitude = side.number_input("Amplitude", 0.001, 10.0, 1.0)
        phase = side.slider("Phase (degrees)", -180, 180, 30)
        snr = side.slider("Input SNR (dB)", -30, 20, -10)
        duration = side.slider("Duration (s)", 2, 40, 8)
        offset = side.number_input("Signal frequency offset (Hz)", -10.0, 10.0, 0.0, 0.1)
        seed = side.number_input("Random seed", 0, 1_000_000, Config.seed)
        clean = make_tone(fs, f0 + offset, duration, amplitude, phase)
        data, noise = add_noise(clean, amplitude, snr, np.random.default_rng(int(seed)))
    else:
        upload = side.file_uploader("WAV file", type=["wav"])
        channel = side.number_input("Channel (0 = first)", 0, 15, 0)
        resample = side.checkbox("Resample to 48 kHz if needed", False)
        if upload is None:
            st.info("Upload a WAV recording to analyse it.")
            st.stop()
        try:
            audio = load_wav(upload, channel=int(channel), resample=resample, max_seconds=30)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        data, fs = audio.data, audio.fs
        st.caption(" | ".join(audio.notes))

    result = lock_in(data, lp, f0)
    cols = st.columns(4)
    cols[0].metric("Amplitude", f"{result.amplitude:.5g}")
    cols[1].metric("Phase (deg)", f"{result.phase_deg:.2f}")
    cols[2].metric("2% settling time", f"{settling_time(lp):.3f} s")
    cols[3].metric("ENBW", f"{enbw_hz(lp):.3g} Hz")

    drift = estimate_frequency_offset(result)
    if clean is None:
        st.caption("Phase is relative to the start of the file, not to the source. "
                   f"Phase-slope offset estimate: {drift:+.3f} Hz (unreliable if the tone is weak).")
        if abs(drift) > 0.05:
            st.warning("A frequency offset makes the averaged amplitude read low. "
                       "Adjust the reference frequency, or use experiments/07.")
    else:
        if offset != 0:
            st.warning("With a frequency offset X and Y beat, so their average (and the "
                       "amplitude above) collapses. See the trace plot.")
        mx, my = mix(noise, fs, f0)
        out_noise = apply_lowpass(mx, lp)[0].var() + apply_lowpass(my, lp)[0].var()
        measured = snr_db(amplitude**2 / 4, out_noise) - snr
        a, b = st.columns(2)
        a.metric("Measured SNR improvement", f"{measured:.1f} dB")
        b.metric("Theory 10·log10(Bin / Bout)", f"{theoretical_improvement_db(lp):.1f} dB")
        st.caption("Output SNR = (A²/4) / (var of filtered noise in X + in Y). "
                   "Bin = fs/2, Bout = 2 × ENBW. Short records make the measured value vary.")

    left, right = st.columns(2)
    if clean is not None:
        left.pyplot(time_figure(time_axis(fs, duration), clean, data, f0))
    else:
        left.pyplot(time_figure(np.arange(len(data)) / fs, data, data, f0))
    right.pyplot(spectrum_figure(data, fs, f0))
    left.pyplot(line_figure([("X", result.t, result.x), ("Y", result.t, result.y)],
                            "Time (s)", "Output", "Lock-in outputs after settling"))
    right.pyplot(response_figure({method: lp}, 6 * cutoff))

    st.subheader("Comparison on the same samples")
    table = [("lock-in", result.amplitude, result.phase_deg)]
    for name, detect in (("FFT peak", fft_peak), ("band-pass", bandpass_estimate)):
        est = detect(data, fs, f0)
        table.append((name, est.amplitude, est.phase_deg))
    rows = []
    for name, amp, ph in table:
        row = {"method": name, "amplitude": amp, "phase (deg)": ph}
        if clean is not None:
            row["amplitude error %"] = 100 * (amp / amplitude - 1)
            row["phase error (deg)"] = phase_error_deg(ph, phase)
        rows.append(row)
    st.dataframe(rows, hide_index=True)
    st.caption("FFT searches ±5 Hz around f0. Band-pass is 20 Hz wide; its RMS amplitude "
               "includes noise, so it reads high at low SNR.")
except ValueError as error:
    st.error(str(error))
