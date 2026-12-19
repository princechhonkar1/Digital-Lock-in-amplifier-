import numpy as np
import pytest

from lockin.config import Config
from lockin.signal_gen import add_noise, make_tone


def test_tone_length_and_phase():
    x = make_tone(48_000, 1000, 0.5, 2.0, 90)
    assert len(x) == 24_000
    assert x[0] == pytest.approx(2.0)


@pytest.mark.parametrize("snr", [20, 0, -30])
def test_noise_calibration(snr):
    clean = make_tone(48_000, 1000, 5.0)
    _, noise = add_noise(clean, 1.0, snr, np.random.default_rng(1))
    assert 10 * np.log10(0.5 / np.mean(noise**2)) == pytest.approx(snr, abs=0.1)
    assert abs(noise.mean()) < 0.02 * noise.std()


@pytest.mark.parametrize("bad", [{"f0": 30_000}, {"cutoff": 0}, {"method": "iir"}])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        Config(**bad)
