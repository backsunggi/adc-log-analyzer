import numpy as np
import pytest

from adcscope.spectrum import SpectrumAccumulator, tone_metrics

FS, NFFT, BITS = 50_000.0, 8192, 12


def psd_of(x):
    acc = SpectrumAccumulator(NFFT)
    segs = x[: len(x) // NFFT * NFFT].reshape(-1, NFFT)
    acc.add_many(segs, np.ones(len(segs), bool))
    return acc.psd_all


def test_ideal_12bit_quantized_sine_enob():
    """이상적 12비트 양자화 정현파의 SNR ≈ 6.02·12 + 1.76 = 74 dB."""
    rng = np.random.default_rng(1)
    k = np.arange(NFFT * 16)
    x = np.round((2**11 - 1) * np.sin(2 * np.pi * 1234.5 / FS * k + rng.uniform(0, 6)))
    m = tone_metrics(psd_of(x), FS, BITS)
    assert m.f0_hz == pytest.approx(1234.5, abs=0.5)
    assert m.amplitude_dbfs == pytest.approx(0.0, abs=0.1)
    assert m.snr_db == pytest.approx(74.0, abs=1.5)
    assert m.enob_bits == pytest.approx(12.0, abs=0.3)


def test_known_harmonic_gives_expected_thd():
    k = np.arange(NFFT * 8)
    w = 2 * np.pi * 1000 / FS
    x = 1500 * np.sin(w * k) + 1500 * 10 ** (-60 / 20) * np.sin(3 * w * k)
    m = tone_metrics(psd_of(x), FS, BITS)
    assert m.thd_db == pytest.approx(-60.0, abs=0.5)
    h3 = [h for h in m.harmonics if h["order"] == 3][0]
    assert h3["dbc"] == pytest.approx(-60.0, abs=0.5)


def test_aliased_harmonic_is_folded():
    """f0=17 kHz, fs=50 kHz → 3차 고조파 51 kHz 는 1 kHz 로 접혀 보인다."""
    k = np.arange(NFFT * 8)
    w = 2 * np.pi * 17_000 / FS
    x = 1500 * np.sin(w * k) + 1.5 * np.sin(3 * w * k)
    m = tone_metrics(psd_of(x), FS, BITS)
    h3 = [h for h in m.harmonics if h["order"] == 3][0]
    assert h3["freq_hz"] == pytest.approx(1_000, abs=10)
