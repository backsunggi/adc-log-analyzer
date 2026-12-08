"""그래프와 리포트(Markdown / HTML / CSV / JSON) 생성."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analyze import AnalysisResult  # noqa: E402
from .glitch import KINDS  # noqa: E402
from .io import open_raw  # noqa: E402
from .logparse import LEVEL_RANK, LogSummary  # noqa: E402
from .spectrum import dbfs_scale  # noqa: E402

# 검증된 범주형 팔레트(고정 순서) + 텍스트/표면 토큰
COLORS = {"spike": "#2a78d6", "saturation": "#eb6834", "stuck": "#1baf7a"}
LEVEL_COLORS = {"WARN": "#eda100", "ERROR": "#e34948"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LABEL_KO = {"spike": "스파이크", "saturation": "포화", "stuck": "고착"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 11, "font.size": 9, "legend.frameon": False, "lines.linewidth": 1.2,
})


# --------------------------------------------------------------------------- #
# 그래프
# --------------------------------------------------------------------------- #
def plot_overview(res: AnalysisResult, path: Path) -> None:
    m = res.meta
    t = np.arange(len(res.env_min)) * res.env_bin / m.fs
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.fill_between(t, res.env_min, res.env_max, color="#9aa7b8", lw=0, step="mid", label="min/max envelope")
    for kind in KINDS:
        ev = [e for e in res.events if e.kind == kind]
        if ev:
            ax.vlines([e.peak_index / m.fs for e in ev], m.code_min, m.code_max, color=COLORS[kind],
                      lw=1.0, alpha=0.85, label=f"{kind} ({len(ev)})")
    ax.axhline(m.code_max, color=INK2, lw=0.8, ls="--")
    ax.axhline(m.code_min, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(0, res.duration_s)
    ax.set_ylim(m.code_min * 1.08, m.code_max * 1.08)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("ADC code [LSB]")
    ax.set_title(f"Capture overview - {res.n_samples:,} samples @ {m.fs / 1e3:g} kS/s, {m.bits}-bit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_gallery(res: AnalysisResult, path: Path, n: int = 6, span: int = 120) -> list[int]:
    """유형별로 골고루, 편차가 큰 순서로 최대 n개 글리치 확대 그림."""
    data = open_raw(res.raw_path, res.meta)
    picks: list = []
    per_kind = {k: sorted([e for e in res.events if e.kind == k], key=lambda e: -abs(e.peak_dev))
                for k in KINDS}
    while len(picks) < n and any(per_kind.values()):
        for k in KINDS:
            if per_kind[k] and len(picks) < n:
                picks.append(per_kind[k].pop(0))
    if not picks:
        return []
    cols = 3
    rows = -(-len(picks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.7 * rows), squeeze=False)
    for ax, e in zip(axes.flat, picks):
        lo = max(0, e.start - span)
        hi = min(len(data), e.end + span)
        x = np.asarray(data[lo:hi], dtype=np.float64)
        t_ms = (np.arange(lo, hi) - e.peak_index) / res.meta.fs * 1e3
        ax.plot(t_ms, x, color=INK2, lw=1.0)
        sel = (np.arange(lo, hi) >= e.start) & (np.arange(lo, hi) < e.end)
        ax.plot(t_ms[sel], x[sel], color=COLORS[e.kind], lw=2.0, marker="o", ms=3)
        ax.set_title(f"{e.kind} @ {e.peak_index / res.meta.fs:.4f} s  (len {e.length})", fontsize=9)
        ax.set_xlabel("ms from event")
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return [e.peak_index for e in picks]


def plot_spectrum(res: AnalysisResult, path: Path) -> None:
    m = res.meta
    scale = dbfs_scale(res.nfft, m.bits)
    f = np.fft.rfftfreq(res.nfft, 1 / m.fs)
    fig, ax = plt.subplots(figsize=(11, 4))
    if res.psd_all is not None:
        ax.plot(f / 1e3, 10 * np.log10(res.psd_all / scale + 1e-20), color="#eb6834", lw=0.9,
                label=f"all segments ({res.n_segments})")
    if res.psd_clean is not None:
        ax.plot(f / 1e3, 10 * np.log10(res.psd_clean / scale + 1e-20), color="#2a78d6", lw=0.9,
                label=f"glitch-free segments ({res.n_clean_segments})")
    mc = res.metrics_clean or res.metrics_all
    if mc:
        ax.annotate("f0", (mc.f0_hz / 1e3, mc.amplitude_dbfs), xytext=(6, 0), textcoords="offset points",
                    color=INK, fontsize=8)
        for h in mc.harmonics:
            y = mc.amplitude_dbfs + h["dbc"]
            if y < mc.noise_floor_dbfs + 10:  # 노이즈에 묻힌 고조파는 라벨 생략
                continue
            ax.annotate(f"H{h['order']}", (h["freq_hz"] / 1e3, y), xytext=(4, 4),
                        textcoords="offset points", color=INK2, fontsize=8)
        txt = (f"SNR {mc.snr_db:.1f} dB   THD {mc.thd_db:.1f} dB\n"
               f"SINAD {mc.sinad_db:.1f} dB   SFDR {mc.sfdr_dbc:.1f} dBc\n"
               f"ENOB {mc.enob_bits:.2f} bit  (glitch-free)")
        ax.text(0.99, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
    ax.set_xlim(0, m.fs / 2e3)
    ax.set_ylim(-140, 5)
    ax.set_xlabel("frequency [kHz]")
    ax.set_ylabel("dBFS")
    ax.set_title(f"Averaged spectrum (Blackman-Harris, NFFT={res.nfft:,})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_log_timeline(res: AnalysisResult, log: LogSummary, path: Path) -> None:
    """위: 글리치 발생 시각(유형별), 아래: 초당 WARN/ERROR 로그 수. 공통 시간축."""
    st = res.meta.start_datetime
    t0 = st.timestamp() if st else (log.first_ts.timestamp() if log.first_ts else 0.0)
    secs = sorted(log.per_second)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 4.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.6]})
    for i, kind in enumerate(KINDS):
        tt = [e.peak_index / res.meta.fs for e in res.events if e.kind == kind]
        a1.scatter(tt, np.full(len(tt), i), s=26, color=COLORS[kind], marker="|", linewidths=2)
    a1.set_yticks(range(len(KINDS)), list(KINDS))
    a1.set_ylim(-0.6, len(KINDS) - 0.4)
    a1.set_title("ADC glitches vs. device log (shared time axis)")
    a1.grid(axis="y", visible=False)

    if secs:
        xs = np.array(secs, dtype=float) - t0
        bottom = np.zeros(len(xs))
        for lvl in ("WARN", "ERROR"):
            ys = np.array([log.per_second[s].get(lvl, 0) + (log.per_second[s].get("CRIT", 0) +
                           log.per_second[s].get("FATAL", 0) if lvl == "ERROR" else 0) for s in secs])
            a2.bar(xs + 0.5, ys, width=0.9, bottom=bottom, color=LEVEL_COLORS[lvl], label=lvl,
                   edgecolor=SURFACE, linewidth=0.6)
            bottom += ys
    a2.set_ylabel("log lines / s")
    a2.set_xlabel("time since capture start [s]")
    a2.legend(loc="upper right", ncol=2)
    a2.set_xlim(0, max(res.duration_s, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_top_templates(log: LogSummary, path: Path, n: int = 8) -> None:
    top = log.top_templates(n)
    if top.empty:
        return
    labels = [f"[{r.level}] {r.module}: {r.template}"[:70] for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(top) + 1))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["count"], color=[LEVEL_COLORS.get(lv, "#6250d6") for lv in top["level"]], height=0.6)
    for yi, c in zip(y, top["count"]):
        ax.text(c, yi, f" {c}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("count")
    ax.set_title("Top WARN/ERROR message templates")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 표 / 리포트
# --------------------------------------------------------------------------- #
def events_frame(res: AnalysisResult) -> pd.DataFrame:
    st = res.meta.start_datetime
    rows = []
    for i, e in enumerate(res.events):
        t_rel = e.peak_index / res.meta.fs
        rows.append({
            "id": i, "kind": e.kind, "start_sample": e.start, "end_sample": e.end, "length": e.length,
            "peak_sample": e.peak_index, "t_rel_s": round(t_rel, 6),
            "timestamp": (pd.Timestamp(st) + pd.Timedelta(seconds=t_rel)).isoformat() if st else "",
            "peak_dev_lsb": round(e.peak_dev, 1),
        })
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(없음)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |")
    return "\n".join(out) + "\n"


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    return str(o)


def write_report(res: AnalysisResult, out_dir: Path, log: LogSummary | None = None,
                 corr: dict | None = None, evaluation: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m = res.meta

    figs = {"overview": fig_dir / "overview.png", "gallery": fig_dir / "glitch_gallery.png",
            "spectrum": fig_dir / "spectrum.png"}
    plot_overview(res, figs["overview"])
    if not plot_gallery(res, figs["gallery"]):
        figs.pop("gallery")
    plot_spectrum(res, figs["spectrum"])
    if log is not None:
        figs["log_timeline"] = fig_dir / "log_timeline.png"
        plot_log_timeline(res, log, figs["log_timeline"])
        if not log.top_templates().empty:
            figs["templates"] = fig_dir / "log_templates.png"
            plot_top_templates(log, figs["templates"])

    ev_df = events_frame(res)
    ev_df.to_csv(out_dir / "glitches.csv", index=False, encoding="utf-8-sig")
    if log is not None and not log.records.empty:
        log.records.drop(columns=["rank"]).to_csv(out_dir / "log_events.csv", index=False, encoding="utf-8-sig")
    if corr is not None and not corr["matches"].empty:
        cm = corr["matches"][["glitch_idx", "dt_ms", "timestamp", "level", "module", "message"]].copy()
        cm["dt_ms"] = cm["dt_ms"].round(2)
        cm.to_csv(out_dir / "glitch_log_matches.csv", index=False, encoding="utf-8-sig")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input": {"file": res.raw_path, "meta": m.__dict__, "n_samples": res.n_samples,
                  "duration_s": round(res.duration_s, 6)},
        "performance": {"elapsed_s": round(res.elapsed_s, 3), **res.stats},
        "glitches": {"counts": res.counts(), "total": len(res.events),
                     "spike_threshold_lsb": round(float(np.median(res.thresholds)), 2)},
        "spectrum": {
            "nfft": res.nfft, "segments": res.n_segments, "clean_segments": res.n_clean_segments,
            "glitch_free": res.metrics_clean.to_dict() if res.metrics_clean else None,
            "all": res.metrics_all.to_dict() if res.metrics_all else None,
        },
    }
    if log is not None:
        summary["log"] = {
            "file": log.path, "total_lines": log.total_lines, "parsed": log.parsed_lines,
            "malformed": log.malformed_lines, "levels": dict(log.level_counts),
            "top_codes": log.top_codes().to_dict("records"),
            "bursts": log.bursts().to_dict("records"),
        }
    if corr is not None:
        summary["correlation"] = {k: v for k, v in corr.items() if k != "matches"}
    if evaluation is not None:
        summary["evaluation_vs_ground_truth"] = evaluation
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")

    md = _markdown(res, log, corr, evaluation, ev_df, figs, out_dir)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    (out_dir / "report.html").write_text(_html(md, figs, out_dir), encoding="utf-8")
    return summary


def _metric_rows(res: AnalysisResult) -> pd.DataFrame:
    rows = []
    for key, label in [("snr_db", "SNR [dB]"), ("thd_db", "THD [dB]"), ("sinad_db", "SINAD [dB]"),
                       ("sfdr_dbc", "SFDR [dBc]"), ("enob_bits", "ENOB [bit]"),
                       ("noise_floor_dbfs", "노이즈 플로어 [dBFS/bin]")]:
        a = getattr(res.metrics_all, key) if res.metrics_all else float("nan")
        c = getattr(res.metrics_clean, key) if res.metrics_clean else float("nan")
        rows.append({"지표": label, "글리치 제외": f"{c:.2f}", "전체 구간": f"{a:.2f}"})
    return pd.DataFrame(rows)


def _markdown(res, log, corr, evaluation, ev_df, figs, out_dir) -> str:
    m = res.meta
    c = res.counts()
    mc = res.metrics_clean or res.metrics_all
    L = []
    L.append("# ADC 덤프 / 장비 로그 분석 리포트\n")
    L.append(f"- 입력: `{Path(res.raw_path).name}` ({res.stats['file_mb']} MB, {res.n_samples:,} 샘플, "
             f"{res.duration_s:.3f} s @ {m.fs:g} S/s, {m.bits}-bit {m.dtype})")
    if m.start_time:
        L.append(f"- 캡처 시작: {m.start_time}")
    L.append(f"- 처리 시간: {res.elapsed_s:.2f} s ({res.stats['throughput_msps']} MS/s)\n")

    L.append("## 1. 요약\n")
    L.append(f"- 글리치 **{len(res.events)}건** — 스파이크 {c['spike']}, 포화 {c['saturation']}, 고착 {c['stuck']}")
    if mc:
        L.append(f"- 기본파 {mc.f0_hz:.2f} Hz, {mc.amplitude_dbfs:.2f} dBFS; 글리치 제외 시 "
                 f"SNR {mc.snr_db:.1f} dB, THD {mc.thd_db:.1f} dB, ENOB {mc.enob_bits:.2f} bit")
    if res.metrics_all and res.metrics_clean:
        d = res.metrics_clean.enob_bits - res.metrics_all.enob_bits
        L.append(f"- 글리치가 포함된 구간까지 넣으면 ENOB가 **{d:.2f} bit 낮아짐** → 글리치가 성능 저하의 주원인")
    if corr and corr["n_glitches"]:
        lift = f"{corr['lift']:.1f}배" if corr["lift"] else "-"
        L.append(f"- 글리치 ±{corr['window_s'] * 1e3:g} ms 안에 WARN/ERROR 로그가 있는 비율 "
                 f"**{corr['match_ratio'] * 100:.1f}%** (우연 기대치 {corr['baseline_ratio'] * 100:.1f}%, {lift})")
    L.append("")

    L.append("## 2. 캡처 개요\n")
    L.append(f"![overview](figures/{figs['overview'].name})\n")
    L.append("## 3. 글리치\n")
    L.append(f"스파이크 판정 임계값(중앙값): {np.median(res.thresholds):.1f} LSB\n")
    if "gallery" in figs:
        L.append(f"![gallery](figures/{figs['gallery'].name})\n")
    L.append("상위 20건 (전체 목록: `glitches.csv`)\n")
    L.append(_md_table(ev_df.head(20)))
    if evaluation:
        L.append("\n### 정답 대비 검출 성능 (샘플 데이터의 ground_truth.json)\n")
        ev_rows = pd.DataFrame([{"유형": k, **v} for k, v in evaluation.items()])
        L.append(_md_table(ev_rows))

    L.append("\n## 4. 스펙트럼 / 동적 성능\n")
    L.append(f"![spectrum](figures/{figs['spectrum'].name})\n")
    L.append(_md_table(_metric_rows(res)))
    if mc and mc.harmonics:
        L.append("\n고조파 (글리치 제외)\n")
        L.append(_md_table(pd.DataFrame(mc.harmonics)))

    if log is not None:
        L.append("\n## 5. 장비 로그\n")
        L.append(f"- 전체 {log.total_lines:,}줄 / 파싱 {log.parsed_lines:,}줄 / 형식 오류 {log.malformed_lines}줄")
        L.append("- 레벨별: " + ", ".join(f"{k} {v}" for k, v in sorted(
            log.level_counts.items(), key=lambda kv: -LEVEL_RANK.get(kv[0], 0))))
        if log.malformed_examples:
            L.append("- 형식 오류 예: " + ", ".join(f"`{repr(x)[1:-1][:40]}`" for x in log.malformed_examples[:3]))
        L.append("")
        if "log_timeline" in figs:
            L.append(f"![timeline](figures/{figs['log_timeline'].name})\n")
        if "templates" in figs:
            L.append(f"![templates](figures/{figs['templates'].name})\n")
        L.append("에러 코드 상위\n")
        L.append(_md_table(log.top_codes()))
        b = log.bursts()
        L.append("\nERROR 버스트 (0.5 s 이내 간격으로 5건 이상)\n")
        L.append(_md_table(b))

    if corr is not None:
        L.append("\n## 6. 글리치 ↔ 로그 상관 분석\n")
        L.append(f"- 매칭 윈도우: ±{corr['window_s'] * 1e3:g} ms")
        L.append(f"- 로그가 동반된 글리치: {corr['matched_glitches']} / {corr['n_glitches']} "
                 f"({corr['match_ratio'] * 100:.1f}%)")
        L.append(f"- 우연히 겹칠 기대 비율: {corr['baseline_ratio'] * 100:.2f}%"
                 + (f" → **{corr['lift']:.1f}배** 높음" if corr["lift"] else ""))
        L.append("\n글리치와 함께 나타난 로그 메시지 (원인 후보)\n")
        L.append(_md_table(pd.DataFrame(corr["top_matched"])))
        L.append("\n> 해석: 위 표에 많이 나오는 메시지는 글리치의 원인 후보이고, 로그 상위에 있지만 여기 없는"
                 " 메시지(예: 버스트성 에러)는 ADC 품질과 무관할 가능성이 높습니다.\n")
    L.append("\n---\n생성 파일: `summary.json`, `glitches.csv`"
             + (", `log_events.csv`" if log is not None else "")
             + (", `glitch_log_matches.csv`" if corr is not None and corr["matched_glitches"] else "") + "\n")
    return "\n".join(L)


def _html(md: str, figs: dict, out_dir: Path) -> str:
    """의존성 없는 간단한 Markdown → HTML 변환 (이미지는 base64 로 내장해 단일 파일)."""
    import re

    def img(mt):
        p = out_dir / mt[2]
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            return f'<img alt="{mt[1]}" src="data:image/png;base64,{b64}">'
        return ""

    def inline(s):
        s = html.escape(s, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        s = re.sub(r"_\((.+?)\)_", r"<i>(\1)</i>", s)
        return s

    out, table, in_list = [], [], False

    def flush_table():
        nonlocal table
        if table:
            rows = [r.strip().strip("|").split(" | ") for r in table if not re.match(r"^\|(---\|)+$", r)]
            h = "".join(f"<th>{inline(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
            out.append(f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>")
            table = []

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if in_list and not line.startswith("- "):
            out.append("</ul>")
            in_list = False
        if line.startswith("!["):
            out.append(re.sub(r"!\[(.*?)\]\((.*?)\)", img, line))
        elif line.startswith("### "):
            out.append(f"<h3>{inline(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{inline(line[2:])}</h1>")
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{inline(line[2:])}</blockquote>")
        elif line.strip() == "---":
            out.append("<hr>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    flush_table()
    if in_list:
        out.append("</ul>")
    css = (
        "body{font-family:system-ui,-apple-system,'Segoe UI','Malgun Gothic','Apple SD Gothic Neo',sans-serif;"
        "max-width:1100px;margin:32px auto;padding:0 20px;color:#0b0b0b;background:#fcfcfb;line-height:1.55}"
        "h1{border-bottom:2px solid #2a78d6;padding-bottom:6px}h2{margin-top:36px;color:#1f4f8a}"
        "img{max-width:100%;border:1px solid #e4e3df;border-radius:6px;margin:8px 0}"
        "table{border-collapse:collapse;font-size:13px;margin:8px 0}"
        "th,td{border:1px solid #e4e3df;padding:4px 8px;text-align:left}th{background:#f1f0ec}"
        "code{background:#f1f0ec;padding:1px 4px;border-radius:3px}"
        "blockquote{border-left:4px solid #2a78d6;margin:8px 0;padding:4px 12px;color:#52514e}"
    )
    return ("<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>"
            f"<title>ADC 분석 리포트</title><style>{css}</style></head><body>"
            + "\n".join(out) + "</body></html>")
