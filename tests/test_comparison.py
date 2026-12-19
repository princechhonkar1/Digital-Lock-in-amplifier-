import io

import numpy as np
import pytest
from scipy.io import wavfile

from lockin.audio_io import load_wav
from lockin.comparison import bandpass_estimate, fft_peak
from lockin.metrics import phase_error_deg
from lockin.signal_gen import make_tone


@pytest.mark.parametrize("method", [fft_peak, bandpass_estimate])
@pytest.mark.parametrize("phase", [-120, 30])
def test_clean_tone(method, phase):
    data = make_tone(48_000, 1000, 2.0, 0.8, phase)
    before = data.copy()
    est = method(data, 48_000, 1000)
    assert est.amplitude == pytest.approx(0.8, rel=0.01)
    assert abs(phase_error_deg(est.phase_deg, phase)) < 0.5
    np.testing.assert_array_equal(data, before)  # input is shared between methods


def wav_bytes(fs, data):
    buffer = io.BytesIO()
    wavfile.write(buffer, fs, data)
    buffer.seek(0)
    return buffer


def test_wav_correct_rate():
    audio = load_wav(wav_bytes(48_000, np.full(100, 16384, dtype=np.int16)))
    assert audio.data[0] == pytest.approx(0.5)


def test_wav_wrong_rate():
    data = np.zeros(4410, dtype=np.int16)
    with pytest.raises(ValueError, match="Sample rate"):
        load_wav(wav_bytes(44_100, data))
    assert len(load_wav(wav_bytes(44_100, data), resample=True).data) == 4800


def test_wav_stereo_needs_channel():
    stereo = np.zeros((100, 2), dtype=np.int16)
    with pytest.raises(ValueError, match="channels"):
        load_wav(wav_bytes(48_000, stereo))
    assert load_wav(wav_bytes(48_000, stereo), channel=1).data.shape == (100,)
