"""단일 패스(single-pass) 스트리밍 분석 드라이버.

파일을 한 번만 순회하면서 다음을 동시에 계산한다.

1. 글리치 검출 (청크 + 겹침 구간, 경계 병합)
2. 개요 그래프용 min/max 엔벨로프 (약 2000개 구간)
3. 누적 스펙트럼 (전체 / 글리치 제외)
4. 기본 통계 (평균, RMS, 최소/최대, 포화 비율)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .glitch import KINDS, GlitchConfig, GlitchEvent, detect_block, merge_events
from .io import AdcMeta, iter_chunks, open_raw
from .spectrum import SpectrumAccumulator, ToneMetrics, tone_metrics


@dataclass
class AnalysisResult:
    meta: AdcMeta
    raw_path: str
    n_samples: int
    events: list[GlitchEvent]
    env_min: np.ndarray
    env_max: np.ndarray
    env_bin: int
    nfft: int
    psd_all: np.ndarray | None
    psd_clean: np.ndarray | None
    metrics_all: ToneMetrics | None
    metrics_clean: ToneMetrics | None
    n_segments: int
    n_clean_segments: int
    stats: dict
    thresholds: list[float]
    elapsed_s: float
    extra: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.meta.fs

    def glitch_times(self) -> np.ndarray:
        """글리치 대표 시각 (epoch 초). start_time 이 없으면 캡처 시작 기준 상대 초."""
        rel = np.array([e.peak_index for e in self.events], dtype=np.float64) / self.meta.fs
        st = self.meta.start_datetime
        return rel + (st.timestamp() if st else 0.0)

    def counts(self) -> dict:
        return {k: sum(1 for e in self.events if e.kind == k) for k in KINDS}


def analyze_adc(
    raw_path: Path,
    meta: AdcMeta,
    cfg: GlitchConfig | None = None,
    chunk: int = 1 << 20,
    nfft: int = 1 << 15,
    env_bins: int = 2000,
    progress: Callable[[float], None] | None = None,
) -> AnalysisResult:
    cfg = cfg or GlitchConfig()
    t_start = time.perf_counter()
    data = open_raw(raw_path, meta)
    n = len(data)
    if n == 0:
        raise ValueError("빈 파일입니다.")

    # nfft 는 데이터보다 길 수 없고, 청크는 nfft 의 배수여야 세그먼트가 정렬된다
    while nfft > n and nfft > 256:
        nfft //= 2
    nfft = min(nfft, n)
    chunk = max(nfft, (chunk // nfft) * nfft)
    overlap = max(64, 2 * cfg.stuck_min_run, 2 * cfg.sat_min_run)

    env_bin = max(1, -(-n // env_bins))
    nb = -(-n // env_bin)
    env_min = np.full(nb, np.inf)
    env_max = np.full(nb, -np.inf)

    acc = SpectrumAccumulator(nfft)
    events: list[GlitchEvent] = []
    thresholds: list[float] = []
    s1 = s2 = 0.0
    vmin, vmax = np.inf, -np.inf
    rail_count = 0

    for core_start, core_end, block, lo in iter_chunks(data, chunk, overlap):
        evs, thr = detect_block(block, lo, core_start, core_end, meta.code_min, meta.code_max, cfg)
        events.extend(evs)
        thresholds.append(thr)
        core = block[core_start - lo: core_end - lo]
        cf = core.astype(np.float64)

        # 통계
        s1 += cf.sum()
        s2 += np.dot(cf, cf)
        vmin, vmax = min(vmin, cf.min()), max(vmax, cf.max())
        rail_count += int(np.count_nonzero((core <= meta.code_min) | (core >= meta.code_max)))

        # 엔벨로프 (reduceat 으로 구간별 min/max)
        b0, b1 = core_start // env_bin, (core_end - 1) // env_bin
        edges = np.maximum(np.arange(b0, b1 + 1) * env_bin, core_start) - core_start
        env_min[b0: b1 + 1] = np.minimum(env_min[b0: b1 + 1], np.minimum.reduceat(cf, edges))
        env_max[b0: b1 + 1] = np.maximum(env_max[b0: b1 + 1], np.maximum.reduceat(cf, edges))

        # 스펙트럼 (청크가 nfft 배수이므로 세그먼트가 전역적으로 정렬됨)
        k = (core_end - core_start) // nfft
        if k:
            segs = core[: k * nfft].reshape(k, nfft)
            clean = np.ones(k, dtype=bool)
            for ev in evs:
                a = (ev.start - core_start) // nfft
                b = (ev.end - 1 - core_start) // nfft
                clean[max(0, a): min(k, b + 1)] = False
            acc.add_many(segs, clean)

        if progress:
            progress(core_end / n)

    events = merge_events(events, cfg.merge_gap)
    elapsed = time.perf_counter() - t_start

    mean = s1 / n
    rms = float(np.sqrt(max(0.0, s2 / n - mean**2)))

    def metrics(psd):
        try:
            return tone_metrics(psd, meta.fs, meta.bits) if psd is not None else None
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return None

    stats = {
        "mean_lsb": round(float(mean), 3),
        "ac_rms_lsb": round(rms, 3),
        "min_code": int(vmin),
        "max_code": int(vmax),
        "rail_samples": rail_count,
        "rail_ratio_ppm": round(rail_count / n * 1e6, 2),
        "mean_v": round(float(meta.to_volts(np.array([mean]))[0]), 6),
        "ac_rms_v": round(rms * meta.vref / meta.full_scale_codes, 6),
        "throughput_msps": round(n / elapsed / 1e6, 2),
        "file_mb": round(Path(raw_path).stat().st_size / 2**20, 2),
    }
    return AnalysisResult(
        meta=meta,
        raw_path=str(raw_path),
        n_samples=n,
        events=events,
        env_min=env_min,
        env_max=env_max,
        env_bin=env_bin,
        nfft=nfft,
        psd_all=acc.psd_all,
        psd_clean=acc.psd_clean,
        metrics_all=metrics(acc.psd_all),
        metrics_clean=metrics(acc.psd_clean),
        n_segments=acc.n_all,
        n_clean_segments=acc.n_clean,
        stats=stats,
        thresholds=thresholds,
        elapsed_s=elapsed,
    )


def evaluate(events: list[GlitchEvent], truth: list[dict], tol: int = 4) -> dict:
    """정답(ground truth)과 비교한 유형별 정밀도/재현율."""
    out = {}
    for kind in KINDS:
        det = [e for e in events if e.kind == kind]
        gt = [t for t in truth if t["kind"] == kind]
        hit_det = set()
        tp = 0
        for t in gt:
            for i, e in enumerate(det):
                if e.start - tol < t["end"] and t["start"] < e.end + tol:
                    tp += 1
                    hit_det.add(i)
                    break
        out[kind] = {
            "truth": len(gt),
            "detected": len(det),
            "true_positive": tp,
            "recall": round(tp / len(gt), 4) if gt else None,
            "precision": round(len(hit_det) / len(det), 4) if det else None,
        }
    return out
