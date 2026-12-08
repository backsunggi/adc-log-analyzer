"""장비 에러 로그 파서 (스트리밍).

지원 형식 예::

    2026-11-20 14:03:12.345 [ERROR] SPI1: CRC mismatch frame=1234 code=0x13
    2026-11-20T14:03:12,345 WARN  PWR  VDD droop 3.12V
    2026-11-20 14:03:12 ERR i2c0 NACK addr=0x48 err=-121

* 줄 단위 스트리밍이라 GB 단위 로그도 메모리 사용량이 일정하다.
  INFO 이하 레벨은 초 단위 카운트만 남기고, WARN 이상만 상세 레코드로 저장한다.
* 숫자/16진수를 ``#`` 으로 치환해 "메시지 템플릿"으로 묶는다
  (예: ``CRC mismatch frame=# code=#``).
"""

from __future__ import annotations

import gzip
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)\s+"
    r"\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARNING|WARN|ERROR|ERR|CRITICAL|CRIT|FATAL)\]?\s+"
    r"(?P<module>[\w./-]+?):?\s+(?P<msg>.*)$",
    re.IGNORECASE,
)
CODE_RE = re.compile(r"\b(?:code|err|errno|status)\s*[=:]\s*(-?0x[0-9a-fA-F]+|-?\d+)", re.IGNORECASE)
NUM_RE = re.compile(r"-?0x[0-9a-fA-F]+|-?\d+(?:\.\d+)?")

LEVEL_ALIASES = {"WARNING": "WARN", "ERR": "ERROR", "CRITICAL": "CRIT", "NOTICE": "INFO"}
LEVEL_RANK = {"TRACE": 0, "DEBUG": 1, "INFO": 2, "WARN": 3, "ERROR": 4, "CRIT": 5, "FATAL": 6}
DETAIL_MIN_RANK = LEVEL_RANK["WARN"]


def parse_ts(s: str) -> datetime:
    s = s.replace(",", ".").replace("T", " ")
    if "." in s:  # 소수점 이하 자릿수를 6자리로 맞춤 (py3.10 fromisoformat 호환)
        head, frac = s.split(".")
        s = f"{head}.{frac.ljust(6, '0')[:6]}"
    return datetime.fromisoformat(s)


def _fmt_ts(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def template(msg: str) -> str:
    return NUM_RE.sub("#", msg).strip()


@dataclass
class LogSummary:
    path: str
    total_lines: int = 0
    parsed_lines: int = 0
    malformed_lines: int = 0
    malformed_examples: list[str] = field(default_factory=list)
    level_counts: Counter = field(default_factory=Counter)
    per_second: dict = field(default_factory=lambda: defaultdict(Counter))  # epoch_s -> level -> n
    records: pd.DataFrame = field(default_factory=pd.DataFrame)  # WARN 이상
    first_ts: datetime | None = None
    last_ts: datetime | None = None

    @property
    def duration_s(self) -> float:
        if self.first_ts and self.last_ts:
            return (self.last_ts - self.first_ts).total_seconds()
        return 0.0

    def top_templates(self, n: int = 10, min_level: str = "WARN") -> pd.DataFrame:
        if self.records.empty:
            return pd.DataFrame(columns=["level", "module", "template", "count"])
        df = self.records[self.records["rank"] >= LEVEL_RANK[min_level]]
        g = df.groupby(["level", "module", "template"]).size().reset_index(name="count")
        return g.sort_values("count", ascending=False).head(n).reset_index(drop=True)

    def top_codes(self, n: int = 10) -> pd.DataFrame:
        if self.records.empty:
            return pd.DataFrame(columns=["module", "code", "count"])
        df = self.records.dropna(subset=["code"])
        g = df.groupby(["module", "code"]).size().reset_index(name="count")
        return g.sort_values("count", ascending=False).head(n).reset_index(drop=True)

    def bursts(self, gap_s: float = 0.5, min_count: int = 5) -> pd.DataFrame:
        """ERROR 이상 로그가 ``gap_s`` 초 이내 간격으로 ``min_count`` 개 이상 연달아 발생한 구간."""
        cols = ["start", "end", "count", "duration_s"]
        if self.records.empty:
            return pd.DataFrame(columns=cols)
        t = np.sort(self.records.loc[self.records["rank"] >= LEVEL_RANK["ERROR"], "t"].to_numpy())
        if t.size == 0:
            return pd.DataFrame(columns=cols)
        breaks = np.flatnonzero(np.diff(t) > gap_s) + 1
        out = [
            (_fmt_ts(c[0]), _fmt_ts(c[-1]), len(c), round(c[-1] - c[0], 3))
            for c in np.split(t, breaks)
            if len(c) >= min_count
        ]
        return pd.DataFrame(out, columns=cols)


def _open(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def parse_log(path: Path, max_records: int = 2_000_000, max_examples: int = 5) -> LogSummary:
    """로그 파일을 한 줄씩 읽어 요약한다. ``.gz`` 압축 파일도 지원."""
    summary = LogSummary(path=str(path))
    rows: list[tuple] = []
    with _open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            summary.total_lines += 1
            m = LINE_RE.match(line)
            if not m:
                summary.malformed_lines += 1
                if len(summary.malformed_examples) < max_examples:
                    summary.malformed_examples.append(line[:200])
                continue
            try:
                ts = parse_ts(m["ts"])
            except ValueError:
                summary.malformed_lines += 1
                continue
            level = m["level"].upper()
            level = LEVEL_ALIASES.get(level, level)
            summary.parsed_lines += 1
            summary.level_counts[level] += 1
            if summary.first_ts is None or ts < summary.first_ts:
                summary.first_ts = ts
            if summary.last_ts is None or ts > summary.last_ts:
                summary.last_ts = ts
            summary.per_second[int(ts.timestamp())][level] += 1
            rank = LEVEL_RANK[level]
            if rank >= DETAIL_MIN_RANK and len(rows) < max_records:
                msg = m["msg"]
                cm = CODE_RE.search(msg)
                rows.append(
                    (ts, ts.timestamp(), level, rank, m["module"], msg, template(msg), cm[1] if cm else None)
                )
    summary.records = pd.DataFrame(
        rows, columns=["timestamp", "t", "level", "rank", "module", "message", "template", "code"]
    )
    return summary


# --------------------------------------------------------------------------- #
# 글리치 ↔ 로그 시간 상관 분석
# --------------------------------------------------------------------------- #
def correlate(
    glitch_times: np.ndarray, summary: LogSummary, window_s: float = 0.05, min_level: str = "WARN"
) -> dict:
    """각 글리치 시각에서 ±window_s 안에 WARN 이상 로그가 있는지 확인.

    우연히 겹칠 기대 비율(baseline)도 함께 계산해, 상관이 의미 있는지 판단할 수 있게 한다.
    """
    res = {
        "window_s": window_s,
        "n_glitches": int(len(glitch_times)),
        "matched_glitches": 0,
        "match_ratio": 0.0,
        "baseline_ratio": 0.0,
        "lift": None,
        "top_matched": [],
        "matches": pd.DataFrame(),
    }
    df = summary.records
    if df.empty or len(glitch_times) == 0:
        return res
    df = df[df["rank"] >= LEVEL_RANK[min_level]].sort_values("t").reset_index(drop=True)
    t_log = df["t"].to_numpy()
    g = np.asarray(glitch_times, dtype=np.float64)

    pos = np.searchsorted(t_log, g)
    best = np.full(g.shape, -1)
    best_dt = np.full(g.shape, np.inf)
    for cand in (pos - 1, pos):
        ok = (cand >= 0) & (cand < len(t_log))
        dt = np.full(g.shape, np.inf)
        dt[ok] = np.abs(t_log[cand[ok]] - g[ok])
        better = dt < best_dt
        best[better] = cand[better]
        best_dt[better] = dt[better]
    hit = best_dt <= window_s

    # 우연 일치 기대치: 로그 이벤트 주변 ±window 구간이 전체 시간에서 차지하는 비율
    span = max(g.max(), t_log.max()) - min(g.min(), t_log.min())
    covered = _union_length(t_log - window_s, t_log + window_s)
    baseline = min(1.0, covered / span) if span > 0 else 0.0

    matches = df.loc[best[hit]].copy()
    matches["dt_ms"] = (t_log[best[hit]] - g[hit]) * 1e3
    matches["glitch_idx"] = np.flatnonzero(hit)
    top = (
        matches.groupby(["module", "template"]).size().reset_index(name="count")
        .sort_values("count", ascending=False).head(8)
    )
    ratio = float(hit.mean())
    res.update(
        matched_glitches=int(hit.sum()),
        match_ratio=ratio,
        baseline_ratio=float(baseline),
        lift=float(ratio / baseline) if baseline > 0 else None,
        top_matched=top.to_dict("records"),
        matches=matches,
    )
    return res


def _union_length(starts: np.ndarray, ends: np.ndarray) -> float:
    """폭이 모두 같은 구간들의 합집합 길이 (벡터화)."""
    if len(starts) == 0:
        return 0.0
    width = float(ends[0] - starts[0])
    s = np.sort(starts)
    return float(np.minimum(np.diff(s), width).sum() + width)
