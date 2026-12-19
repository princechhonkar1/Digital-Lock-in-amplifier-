import numpy as np
import pytest

from lockin.filters import apply_lowpass, design_lowpass, design_taps, frequency_response


@pytest.mark.parametrize("method", ["window", "remez"])
@pytest.mark.parametrize("cutoff", [0.5, 5.0, 50.0])
@pytest.mark.parametrize("numtaps", [89, 133, 265])
def test_response(method, cutoff, numtaps):
    lp = design_lowpass(48_000, cutoff, numtaps, method)
    gain = frequency_response(lp, np.array([0.0, 3 * cutoff, 2000.0]))
    assert gain[0] == pytest.approx(1.0, abs=1e-3)
    assert gain[1] < 0.03
    assert gain[2] < 0.001


def test_invalid_designs():
    with pytest.raises(ValueError):
        design_lowpass(48_000, 30_000)
    with pytest.raises(ValueError):
        design_taps(200, 5, 11, "window")   # no usable transition band
    with pytest.raises(ValueError):
        design_taps(200, 5, 132, "window")  # even length


def test_too_short_signal():
    with pytest.raises(ValueError, match="too short"):
        apply_lowpass(np.zeros(100), design_lowpass(48_000, 5.0))
