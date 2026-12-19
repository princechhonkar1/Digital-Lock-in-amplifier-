import numpy as np
import pytest

from lockin import metrics
from lockin.filters import apply_lowpass, design_lowpass
from lockin.lockin import mix


def test_phase_wrapping():
    assert metrics.phase_error_deg(179, -179) == pytest.approx(-2)
    assert metrics.phase_error_deg(-179, 179) == pytest.approx(2)


def test_settling_longer_for_narrower_filter():
    assert metrics.settling_time(design_lowpass(48_000, 1)) > metrics.settling_time(
        design_lowpass(48_000, 10))


def test_noise_gain_matches_theory():
    """Simulated output noise must agree with the ENBW formula."""
    lp = design_lowpass(48_000, 50)
    noise = np.random.default_rng(5).normal(size=48_000 * 40)
    mx, my = mix(noise, 48_000, 1000)
    out_power = apply_lowpass(mx, lp)[0].var() + apply_lowpass(my, lp)[0].var()
    measured = metrics.snr_db(0.25, out_power) - metrics.snr_db(0.5, 1.0)
    assert measured == pytest.approx(metrics.theoretical_improvement_db(lp), abs=0.3)
