"""더미(샘플) 데이터 생성기.

실제 장비 없이도 전체 파이프라인을 시험할 수 있도록 다음을 만든다.

* ``adc_capture.bin``  : 12비트 ADC 원시 덤프 (int16 리틀엔디언)
                         정현파 + 2·3차 고조파 + 가우시안 노이즈 + 양자화
                         + 인위적으로 주입한 스파이크/포화/고착 글리치
* ``adc_capture.json`` : 메타데이터 사이드카 (fs, bits, start_time ...)
* ``device.log``       : 같은 시간대의 장비 로그. 일부 에러는 글리치와 시간적으로
                         연관되어 있고 (SPI CRC, DMA underrun 등), 일부는 무관한 잡음이다
                         (I2C NACK 버스트 등). 깨진 줄도 섞여 있다.
* ``ground_truth.json``: 주입한 글리치의 정답 위치 (검출 성능 평가용)

``--size-mb`` 로 GB 단위 파일도 청크 단위로 생성할 수 있다 (메모리 일정).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .io import AdcMeta


def _place(rng, n_events, lo, hi, min_gap, taken):
    """다른 이벤트와 min_gap 이상 떨어진 위치를 n_events 개 뽑는다."""
    out = []
    tries = 0
    while len(out) < n_events and tries < n_events * 200:
        tries += 1
        p = int(rng.integers(lo, hi))
        if all(abs(p - q) >= min_gap for q in taken):
            out.append(p)
            taken.append(p)
    return sorted(out)


def generate(
    out_dir: Path,
    fs: float = 50_000.0,
    duration_s: float = 40.0,
    bits: int = 12,
    f0: float = 1234.5,
    amp_dbfs: float = -1.0,
    noise_lsb: float = 0.8,
    h2_dbc: float = -72.0,
    h3_dbc: float = -66.0,
    n_spike: int = 40,
    n_sat: int = 6,
    n_stuck: int = 5,
    seed: int = 7,
    start_time: str = "2026-11-20 14:00:00",
    chunk: int = 1 << 22,
    write_log: bool = True,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    meta = AdcMeta(fs=fs, bits=bits, dtype="int16", signed=True, vref=3.3, start_time=start_time,
                   channel="CH0", extra={"source": "adcscope synth", "f0_hz": f0})
    cmin, cmax = meta.code_min, meta.code_max
    amp = 2 ** (bits - 1) * 10 ** (amp_dbfs / 20)

    # ---- 글리치 정답 배치 ---------------------------------------------------- #
    # 이벤트 수는 길이에 비례해 늘려 대용량 생성 시에도 밀도를 유지
    scale = duration_s / 40.0  # 기본값(40 s)에서 n_spike 개, 길이에 비례
    taken: list[int] = []
    margin = 2000
    min_gap = int(min(fs * 0.02, max(600, n // max(1, 4 * (n_spike + n_sat + n_stuck)))))
    spikes = _place(rng, max(1, int(n_spike * scale)), margin, n - margin, min_gap, taken)
    sats = _place(rng, max(1, int(n_sat * scale)), margin, n - margin, min_gap, taken)
    stucks = _place(rng, max(1, int(n_stuck * scale)), margin, n - margin, min_gap, taken)

    truth = []
    for p in spikes:
        width = int(rng.choice([1, 1, 1, 2]))
        mag = float(rng.uniform(150, 1500)) * rng.choice([-1, 1])
        truth.append({"kind": "spike", "start": p, "end": p + width, "magnitude_lsb": round(mag, 1)})
    for p in sats:
        length = int(rng.integers(10, 60))
        rail = int(rng.choice([cmin, cmax]))
        truth.append({"kind": "saturation", "start": p, "end": p + length, "rail": rail})
    for p in stucks:
        length = int(rng.integers(64, 600))
        zero = bool(rng.random() < 0.5)
        truth.append({"kind": "stuck", "start": p, "end": p + length, "mode": "zero" if zero else "hold"})
    truth.sort(key=lambda d: d["start"])

    # ---- 청크 단위 파형 생성 -------------------------------------------------- #
    raw_path = out_dir / "adc_capture.bin"
    w0 = 2 * np.pi * f0 / fs
    a2 = amp * 10 ** (h2_dbc / 20)
    a3 = amp * 10 ** (h3_dbc / 20)
    with open(raw_path, "wb") as fh:
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            k = np.arange(s, e, dtype=np.float64)
            x = amp * np.sin(w0 * k) + a2 * np.sin(2 * w0 * k + 0.3) + a3 * np.sin(3 * w0 * k + 1.1)
            x += rng.normal(0, noise_lsb, e - s)
            x = np.clip(np.round(x), cmin, cmax)
            for ev in truth:
                a, b = ev["start"], ev["end"]
                if b <= s or a >= e:
                    continue
                aa, bb = max(a, s) - s, min(b, e) - s
                if ev["kind"] == "spike":
                    x[aa:bb] += ev["magnitude_lsb"]
                elif ev["kind"] == "saturation":
                    x[aa:bb] = ev["rail"]
                elif ev["mode"] == "zero":
                    x[aa:bb] = 0
                else:
                    hold = x[aa - 1] if aa > 0 else 0
                    x[aa:bb] = hold
            x = np.clip(x, cmin, cmax).astype("<i2")
            fh.write(x.tobytes())
    meta.save(out_dir / "adc_capture.json")
    (out_dir / "ground_truth.json").write_text(
        json.dumps({"fs": fs, "n_samples": n, "events": truth}, indent=1), encoding="utf-8"
    )

    log_path = None
    if write_log:
        log_path = out_dir / "device.log"
        _write_log(log_path, rng, meta, truth, duration_s)

    return {"raw": str(raw_path), "n_samples": n, "bytes": n * 2, "n_events": len(truth),
            "log": str(log_path) if log_path else None}


# --------------------------------------------------------------------------- #
# 로그 생성
# --------------------------------------------------------------------------- #
def _fmt(t0: datetime, sec: float) -> str:
    return (t0 + timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _write_log(path: Path, rng, meta: AdcMeta, truth: list[dict], duration_s: float) -> None:
    t0 = meta.start_datetime
    fs = meta.fs
    lines: list[tuple[float, str]] = []

    def add(sec, level, module, msg):
        lines.append((sec, f"{_fmt(t0, sec)} [{level}] {module}: {msg}"))

    add(0.0, "INFO", "SYS", f"acquisition start fs={int(fs)} bits={meta.bits}")
    # 하트비트 (0.5 s 주기)
    seq = 0
    for sec in np.arange(0.5, duration_s, 0.5):
        seq += 1
        add(float(sec), "INFO", "SYS", f"heartbeat seq={seq} temp={36 + rng.normal(0, 0.3):.1f}C")
        if rng.random() < 0.3:
            add(float(sec + rng.uniform(0, 0.4)), "DEBUG", "SPI1", f"frames ok={int(fs * 0.5 / 256)}")

    frame = 1000
    for ev in truth:
        t = ev["start"] / fs
        if ev["kind"] == "spike" and rng.random() < 0.8:  # 80%는 로그에 흔적이 남음
            frame += int(rng.integers(50, 4000))
            add(t + rng.uniform(0.0005, 0.008), "ERROR", "SPI1", f"CRC mismatch frame={frame} code=0x13")
        elif ev["kind"] == "saturation":
            add(t - rng.uniform(0, 0.003), "WARN", "AFE", "input over-range ch=0 code=0x21")
        elif ev["kind"] == "stuck":
            add(t + rng.uniform(0.001, 0.01), "WARN", "SPI1", "timeout waiting for DRDY code=0x31")
            add(t + (ev["end"] - ev["start"]) / fs + rng.uniform(0.001, 0.005), "ERROR", "DMA",
                "FIFO underrun, buffer re-armed code=0x42")

    # 글리치와 무관한 배경 에러/경고
    for sec in rng.uniform(0.05 * duration_s, 0.95 * duration_s, int(max(6, duration_s * 0.3))):
        add(float(sec), "WARN", "PWR", f"VDD droop {3.3 - rng.uniform(0.05, 0.2):.2f}V code=0x50")
    # 무관한 I2C 에러 버스트 (상관 분석이 걸러내야 하는 대상)
    burst_len = min(1.5, 0.2 * duration_s)
    for burst_t in rng.uniform(0.1 * duration_s, 0.9 * duration_s - burst_len, max(1, int(duration_s / 30))):
        for dt in np.sort(rng.uniform(0, burst_len, 12)):
            add(float(burst_t + dt), "ERROR", "I2C0", "NACK addr=0x48 err=-121")
    add(duration_s - 0.01, "INFO", "SYS", "acquisition stop")

    lines.sort(key=lambda x: x[0])
    text = [ln for _, ln in lines]
    # 깨진 줄 섞기 (파서 견고성 확인용)
    for bad in ["--- watchdog kicked ---", "2026-11-20 14:00:1", "\x00\x00garbage\x7f"]:
        text.insert(int(rng.integers(1, len(text))), bad)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
