import numpy as np
import pytest

from lockin.filters import design_lowpass
from lockin.lockin import estimate_frequency_offset, lock_in
from lockin.metrics import phase_error_deg
from lockin.signal_gen import add_noise, make_tone

FS, F0 = 48_000, 1000.0


@pytest.mark.parametrize("method", ["window", "remez"])
@pytest.mark.parametrize("phase", [-150, -60, 0, 45, 179])
def test_noiseless_recovery(method, phase):
    result = lock_in(make_tone(FS, F0, 2.0, 0.7, phase), design_lowpass(FS, 5, 133, method), F0)
    assert result.amplitude == pytest.approx(0.7, rel=2e-3)
    assert abs(phase_error_deg(result.phase_deg, phase)) < 0.1


def test_recovery_at_minus_30_db():
    noisy, _ = add_noise(make_tone(FS, F0, 20.0, 1.0, 40), 1.0, -30, np.random.default_rng(3))
    result = lock_in(noisy, design_lowpass(FS, 1.0), F0)
    assert result.amplitude == pytest.approx(1.0, abs=0.1)
    assert abs(phase_error_deg(result.phase_deg, 40)) < 6


@pytest.mark.parametrize("offset", [-1.5, 0.5, 2.0])
def test_frequency_offset(offset):
    result = lock_in(make_tone(FS, F0 + offset, 4.0), design_lowpass(FS, 10), F0)
    assert estimate_frequency_offset(result) == pytest.approx(offset, abs=0.01)
    assert result.amplitude_trace.mean() == pytest.approx(1.0, abs=0.01)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        lock_in(np.full(96_000, np.nan), design_lowpass(FS, 5), F0)
