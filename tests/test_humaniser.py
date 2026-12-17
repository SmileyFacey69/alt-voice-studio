import numpy as np
import pytest
from unittest.mock import patch

from speechscore.humaniser import (
    BypassHumaniser,
    HumaniserFilter,
    HumaniserParams,
    PRESETS,
)
from speechscore.humaniser import fftconvolve


def test_exactly_26_params():
    names = HumaniserParams.param_names()
    assert len(names) == 26
    groups = HumaniserParams.groups()
    assert [len(groups[k]) for k in ("fir_linear", "vocal_fold", "biological")] == [10, 8, 8]


def test_vector_roundtrip():
    p = HumaniserParams(chest_resonance_db=3.0)
    v = p.as_vector()
    assert v.shape == (26,)
    assert HumaniserParams.from_vector(v) == p
    with pytest.raises(ValueError):
        HumaniserParams.from_vector([1.0, 2.0])


def test_param_bounds():
    with pytest.raises(Exception):
        HumaniserParams(room_size=2.0)


def test_bypass_is_identity():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    y = BypassHumaniser().process(x, 48000)
    assert np.array_equal(x, y)
    assert np.all(BypassHumaniser().param_vector() == 0)


def test_filter_changes_signal_and_preserves_length():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(48000) * 0.1
    h = HumaniserFilter(preset="broadcast")
    y = h.process(x, 48000)
    assert len(y) == len(x)
    assert np.isfinite(y).all()
    assert not np.allclose(x, y)


def test_single_fir_convolution_pass():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(4800) * 0.1
    h = HumaniserFilter()
    with patch("speechscore.humaniser.fftconvolve", wraps=fftconvolve) as mock:
        h.process(x, 48000)
    assert mock.call_count == 1


def test_stereo_processing():
    x = np.random.default_rng(3).standard_normal((4800, 2)) * 0.1
    y = HumaniserFilter().process(x, 48000)
    assert y.shape == x.shape


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_presets_valid(name):
    h = HumaniserFilter(preset=name)
    assert h.param_vector().shape == (26,)
    assert np.isfinite(h.param_vector()).all()


def test_fit_from_reference(speech_wav):
    import soundfile as sf

    x, sr = sf.read(str(speech_wav), dtype="float32")
    params = HumaniserFilter.fit_from_reference(x, sr)
    assert len(params.param_names()) == 26
    assert np.isfinite(params.as_vector()).all()


def test_breaths_inserted_at_boundaries():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(48000 * 3) * 0.05
    h = HumaniserFilter(HumaniserParams(breath_in_gain_db=-12.0))
    y = h.process(x, 48000, phrase_boundaries=[(1000, 2000)], phoneme_segments=[(1000, 1500), (1500, 2000)])
    assert len(y) == len(x)
    # breath lands just before 1000 ms -> energy there should exceed the quiet noise baseline
    pre = np.sqrt(np.mean(y[int(0.75 * 48000): int(0.99 * 48000)] ** 2))
    far = np.sqrt(np.mean(y[int(2.2 * 48000): int(2.4 * 48000)] ** 2))
    assert pre > far
