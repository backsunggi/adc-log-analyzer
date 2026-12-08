import numpy as np
import pytest

from adcscope.glitch import GlitchConfig, detect_block, interp_residual, merge_events

CMIN, CMAX = -2048, 2047


def sine(n=20_000, fs=50_000, f0=1234.5, amp=1800, noise=0.8, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    x = amp * np.sin(2 * np.pi * f0 / fs * k) + rng.normal(0, noise, n)
    return np.clip(np.round(x), CMIN, CMAX).astype(np.int16)


def detect(x, cfg=None):
    evs, _ = detect_block(x, 0, 0, len(x), CMIN, CMAX, cfg or GlitchConfig())
    return merge_events(evs, (cfg or GlitchConfig()).merge_gap)


def test_interp_residual_is_tiny_for_oversampled_sine():
    k = np.arange(2000)
    x = 1800 * np.sin(2 * np.pi * k / 40)  # 40 샘플/주기
    assert np.max(np.abs(interp_residual(x))) < 0.5  # 메디안 필터였다면 ~90 LSB


def test_clean_signal_has_no_false_positive():
    assert detect(sine()) == []


@pytest.mark.parametrize("width", [1, 2, 3])
def test_spike_detected_with_exact_extent(width):
    x = sine().astype(np.int32)
    x[5000:5000 + width] += 400
    evs = detect(np.clip(x, CMIN, CMAX).astype(np.int16))
    assert len(evs) == 1
    e = evs[0]
    assert (e.kind, e.start, e.end) == ("spike", 5000, 5000 + width)
    assert abs(abs(e.peak_dev) - 400) < 10


def test_saturation_and_stuck():
    x = sine()
    x[3000:3020] = CMAX
    x[9000:9100] = 0
    evs = detect(x)
    kinds = {(e.kind, e.start, e.end) for e in evs}
    assert ("saturation", 3000, 3020) in kinds
    assert any(k == "stuck" and abs(s - 9000) <= 1 and en == 9100 for k, s, en in kinds)
    assert not any(e.kind == "spike" for e in evs)  # 구간 경계를 스파이크로 중복 판정하지 않음


def test_event_across_chunk_boundary_is_merged():
    x = sine(n=40_000)
    x[19_950:20_150] = 123  # 청크 경계(20000)에 걸친 고착
    cfg = GlitchConfig()
    evs = []
    for core_start in (0, 20_000):
        core_end = core_start + 20_000
        lo, hi = max(0, core_start - 64), min(len(x), core_end + 64)
        e, _ = detect_block(x[lo:hi], lo, core_start, core_end, CMIN, CMAX, cfg)
        evs += e
    merged = merge_events(evs, cfg.merge_gap)
    stuck = [e for e in merged if e.kind == "stuck"]
    assert len(stuck) == 1 and stuck[0].start == 19_950 and stuck[0].end == 20_150
