"""글리치(Glitch) 검출.

세 가지 유형을 검출한다.

* ``spike``      : 순간적인 튀는 값. 주변 4샘플로 만든 3차 보간 예측값과의
                   잔차가 강건(robust) 임계값을 넘으면 검출.
* ``saturation`` : ADC 레일(최소/최대 코드)에 연속으로 붙어 있는 구간.
* ``stuck``      : 같은 코드가 비정상적으로 오래 반복되는 구간 (통신 끊김, 0 채움 등).

왜 3차 보간 예측인가?
    단순 이동 메디안 필터는 정현파의 꼭지점을 깎아 먹어서 (샘플/주기가 40 정도면
    진폭의 ~5%) 오검출이 쏟아진다. 이웃 4점 라그랑주 보간
    ``x̂[n] = (-x[n-2] + 4x[n-1] + 4x[n+1] - x[n+2]) / 6`` 은 정현파에 대한 오차가
    O(ω⁴) 이라 같은 조건에서 오차가 진폭의 1e-4 수준이다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

KINDS = ("spike", "saturation", "stuck")


@dataclass
class GlitchConfig:
    spike_k: float = 8.0  # 잔차 임계값 = spike_k × σ_robust
    spike_min_lsb: float = 16.0  # 임계값 하한 [LSB] (노이즈가 매우 작을 때 과검출 방지)
    sat_margin: int = 0  # 레일에서 이 코드 수 이내면 포화로 간주
    sat_min_run: int = 3  # 포화로 판정할 최소 연속 샘플 수
    stuck_min_run: int = 32  # 고착으로 판정할 최소 연속 동일값 샘플 수
    merge_gap: int = 8  # 이 샘플 수 이내로 떨어진 같은 유형 이벤트는 하나로 병합
    guard: int = 4  # 포화/고착 구간 경계 ±guard 샘플에서는 스파이크 판정 억제


@dataclass
class GlitchEvent:
    start: int  # 시작 샘플 인덱스 (포함)
    end: int  # 끝 샘플 인덱스 (제외)
    kind: str
    peak_index: int  # 대표 샘플 인덱스 (스파이크: 잔차 최대 지점)
    peak_dev: float  # 스파이크: 예측 대비 편차 [LSB], 포화/고착: 해당 코드값

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["length"] = self.length
        return d


# --------------------------------------------------------------------------- #
# 보조 함수
# --------------------------------------------------------------------------- #
def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """불리언 마스크에서 True 연속 구간의 (starts, ends[exclusive]) 를 반환."""
    if mask.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(padded)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def interp_residual(x: np.ndarray) -> np.ndarray:
    """이웃 4샘플 3차 보간 예측값과의 잔차. 양 끝 2샘플은 0."""
    x = x.astype(np.float64, copy=False)
    r = np.zeros_like(x)
    if x.size >= 5:
        pred = (-x[:-4] + 4.0 * x[1:-3] + 4.0 * x[3:-1] - x[4:]) / 6.0
        r[2:-2] = x[2:-2] - pred
    return r


def robust_sigma(r: np.ndarray, max_samples: int = 200_000) -> float:
    """MAD 기반 표준편차 추정 (스파이크에 영향받지 않음). 큰 배열은 등간격 부분추출."""
    if r.size == 0:
        return 0.0
    step = max(1, r.size // max_samples)
    s = r[::step]
    med = np.median(s)
    return 1.4826 * float(np.median(np.abs(s - med)))


KERNEL = np.array([1 / 6, -2 / 3, 1.0, -2 / 3, 1 / 6])  # 오차 e → 보간 잔차 r 의 임펄스 응답


def _refine_spike(r: np.ndarray, a: int, b: int, thr: float, max_len: int = 6):
    """보간 잔차는 스파이크를 KERNEL 모양으로 ±2샘플까지 번지게 한다.

    잔차 r = KERNEL * e (컨볼루션) 이므로, 후보 구간 [a, b) 안에서 가장 짧은 연속 구간
    S 를 찾아 r ≈ KERNEL * e_S 를 최소자승으로 풀고, 남은 잔차가 thr/2 미만이 되면
    S 를 실제 오염 샘플로, e_S 를 실제 글리치 크기로 본다 (희소 역컨볼루션).
    Returns: (start, end, e[start:end])
    """
    lo, hi = max(0, a - 2), min(r.size, b + 2)
    rw = r[lo:hi]
    n = hi - lo
    best = None
    for length in range(1, min(max_len, b - a) + 1):
        for p in range(a, b - length + 1):
            m = np.zeros((n, length))
            for j in range(length):
                c = p + j - lo  # KERNEL 중심 위치
                for k, kv in enumerate(KERNEL):
                    q = c + k - 2
                    if 0 <= q < n:
                        m[q, j] = kv
            e, *_ = np.linalg.lstsq(m, rw, rcond=None)
            err = float(np.max(np.abs(rw - m @ e)))
            if best is None or err < best[0]:
                best = (err, p, length, e)
        if best[0] < thr / 2:
            break
    _, p, length, e = best
    return p, p + length, e


# --------------------------------------------------------------------------- #
# 블록 단위 검출
# --------------------------------------------------------------------------- #
def detect_block(
    block: np.ndarray,
    block_start: int,
    core_start: int,
    core_end: int,
    code_min: int,
    code_max: int,
    cfg: GlitchConfig,
    sigma: float | None = None,
) -> tuple[list[GlitchEvent], float]:
    """하나의 (패딩된) 블록에서 글리치를 검출한다.

    반환되는 이벤트는 [core_start, core_end) 로 잘려 있으므로
    청크들을 이어 붙인 뒤 :func:`merge_events` 로 경계에서 다시 합쳐야 한다.

    Returns:
        (events, threshold_lsb)
    """
    x = np.asarray(block)
    n = x.size
    events: list[GlitchEvent] = []
    if n == 0:
        return events, 0.0

    # ---- 포화 -------------------------------------------------------------- #
    rail = (x >= code_max - cfg.sat_margin) | (x <= code_min + cfg.sat_margin)
    s_st, s_en = runs(rail)
    keep = (s_en - s_st) >= cfg.sat_min_run
    s_st, s_en = s_st[keep], s_en[keep]

    # ---- 고착 (같은 값 반복) ------------------------------------------------ #
    same = np.zeros(n, dtype=bool)
    if n > 1:
        eq = x[1:] == x[:-1]
        same[1:] |= eq
        same[:-1] |= eq
    same &= ~rail  # 레일 고정은 포화로 분류
    t_st, t_en = runs(same)
    keep = (t_en - t_st) >= cfg.stuck_min_run
    t_st, t_en = t_st[keep], t_en[keep]

    # ---- 스파이크 ----------------------------------------------------------- #
    r = interp_residual(x)
    if sigma is None:
        sigma = robust_sigma(r)
    thr = max(cfg.spike_k * sigma, cfg.spike_min_lsb)
    absr = np.abs(r)
    spike = absr > thr
    # 포화/고착 구간과 그 경계 부근은 스파이크로 중복 판정하지 않음
    if len(s_st) or len(t_st):
        guard = np.zeros(n + 1, dtype=np.int32)
        for a, b in zip(np.concatenate((s_st, t_st)), np.concatenate((s_en, t_en))):
            guard[max(0, a - cfg.guard)] += 1
            guard[min(n, b + cfg.guard)] -= 1
        spike &= np.cumsum(guard[:-1]) == 0

    idx = np.flatnonzero(spike)
    if idx.size:
        breaks = np.flatnonzero(np.diff(idx) > cfg.merge_gap) + 1
        groups = np.split(idx, breaks)
        for g in groups:
            a, b = int(g[0]), int(g[-1]) + 1
            ra, rb, dev = _refine_spike(r, a, b, thr)
            pk = ra + int(np.argmax(np.abs(dev)))
            events.append(GlitchEvent(ra, rb, "spike", pk, float(dev[pk - ra])))

    for a, b in zip(s_st, s_en):
        events.append(GlitchEvent(int(a), int(b), "saturation", int(a), float(x[a])))
    for a, b in zip(t_st, t_en):
        events.append(GlitchEvent(int(a), int(b), "stuck", int(a), float(x[a])))

    # ---- 전역 인덱스로 변환 후 core 구간으로 자르기 ------------------------- #
    out: list[GlitchEvent] = []
    for ev in events:
        gs, ge = ev.start + block_start, ev.end + block_start
        if ge <= core_start or gs >= core_end:
            continue
        gp = ev.peak_index + block_start
        cs, ce = max(gs, core_start), min(ge, core_end)
        if not cs <= gp < ce:
            gp = cs
        out.append(GlitchEvent(cs, ce, ev.kind, gp, ev.peak_dev))
    return out, thr


def merge_events(events: list[GlitchEvent], gap: int) -> list[GlitchEvent]:
    """같은 유형이면서 ``gap`` 샘플 이내로 붙어 있는 이벤트를 병합 (청크 경계 복원)."""
    merged: list[GlitchEvent] = []
    for kind in KINDS:
        evs = sorted((e for e in events if e.kind == kind), key=lambda e: e.start)
        cur: GlitchEvent | None = None
        for e in evs:
            if cur is not None and e.start - cur.end <= gap:
                better = abs(e.peak_dev) > abs(cur.peak_dev) if kind == "spike" else False
                cur = GlitchEvent(
                    cur.start,
                    max(cur.end, e.end),
                    kind,
                    e.peak_index if better else cur.peak_index,
                    e.peak_dev if better else cur.peak_dev,
                )
            else:
                if cur is not None:
                    merged.append(cur)
                cur = e
        if cur is not None:
            merged.append(cur)
    merged.sort(key=lambda e: e.start)
    return merged
