"""명령행 인터페이스.

사용 예::

    adcscope generate --out sample_data                     # 샘플 데이터 생성
    adcscope analyze sample_data/adc_capture.bin \\
        --log sample_data/device.log --out report             # 전체 분석 + 리포트
    adcscope logs sample_data/device.log                     # 로그만 빠르게 요약
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__


def _progress_bar(prefix: str):
    last = [0.0]

    def cb(frac: float):
        now = time.perf_counter()
        if frac >= 1.0 or now - last[0] > 0.2:
            last[0] = now
            bar = "#" * int(frac * 30)
            sys.stderr.write(f"\r{prefix} [{bar:<30}] {frac * 100:5.1f}%")
            if frac >= 1.0:
                sys.stderr.write("\n")
            sys.stderr.flush()

    return cb


def cmd_generate(a) -> int:
    from .synth import generate

    duration = a.duration
    if a.size_mb:
        duration = a.size_mb * 2**20 / 2 / a.fs
    info = generate(a.out, fs=a.fs, duration_s=duration, bits=a.bits, f0=a.f0, seed=a.seed,
                    write_log=not a.no_log)
    print(f"생성 완료: {info['raw']}  ({info['bytes'] / 2**20:.1f} MB, {info['n_samples']:,} 샘플, "
          f"글리치 {info['n_events']}건)")
    if info["log"]:
        print(f"로그: {info['log']}")
    return 0


def cmd_analyze(a) -> int:
    from .analyze import analyze_adc, evaluate
    from .glitch import GlitchConfig
    from .io import resolve_meta
    from .logparse import correlate, parse_log
    from .report import write_report

    raw = Path(a.input)
    if not raw.exists():
        print(f"입력 파일이 없습니다: {raw}", file=sys.stderr)
        return 2
    try:
        meta = resolve_meta(raw, fs=a.fs, bits=a.bits, dtype=a.dtype, vref=a.vref, start_time=a.start_time,
                            signed=(None if a.unsigned is None else not a.unsigned))
    except ValueError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    cfg = GlitchConfig(spike_k=a.spike_k, spike_min_lsb=a.spike_min_lsb, sat_min_run=a.sat_min_run,
                       stuck_min_run=a.stuck_min_run)
    res = analyze_adc(raw, meta, cfg, chunk=a.chunk, nfft=a.nfft,
                      progress=None if a.quiet else _progress_bar("ADC 분석"))

    log = corr = None
    if a.log:
        t = time.perf_counter()
        log = parse_log(Path(a.log))
        if not a.quiet:
            print(f"로그 파싱: {log.total_lines:,}줄, {time.perf_counter() - t:.2f}s", file=sys.stderr)
        corr = correlate(res.glitch_times(), log, window_s=a.window_ms / 1e3)

    evaluation = None
    gt_path = Path(a.truth) if a.truth else raw.parent / "ground_truth.json"
    if gt_path.exists():
        evaluation = evaluate(res.events, json.loads(gt_path.read_text(encoding="utf-8"))["events"])

    summary = write_report(res, Path(a.out), log, corr, evaluation)
    c = summary["glitches"]["counts"]
    print(f"\n글리치 {summary['glitches']['total']}건 (spike {c['spike']}, saturation {c['saturation']}, "
          f"stuck {c['stuck']})  처리 {res.elapsed_s:.2f}s, {res.stats['throughput_msps']} MS/s")
    mc = res.metrics_clean or res.metrics_all
    if mc:
        print(f"f0={mc.f0_hz:.2f} Hz  SNR={mc.snr_db:.1f} dB  THD={mc.thd_db:.1f} dB  ENOB={mc.enob_bits:.2f} bit")
    if corr:
        print(f"로그 동반 글리치 {corr['match_ratio'] * 100:.1f}% (우연 기대치 {corr['baseline_ratio'] * 100:.1f}%)")
    print(f"리포트: {Path(a.out) / 'report.html'}")
    if a.fail_on_glitch and summary["glitches"]["total"] > 0:
        return 1
    return 0


def cmd_logs(a) -> int:
    from .logparse import parse_log

    log = parse_log(Path(a.input))
    print(f"{a.input}: {log.total_lines:,}줄 (파싱 {log.parsed_lines:,}, 형식오류 {log.malformed_lines})")
    print(f"기간: {log.first_ts} ~ {log.last_ts} ({log.duration_s:.1f}s)")
    print("레벨: " + ", ".join(f"{k}={v}" for k, v in log.level_counts.most_common()))
    print("\n[상위 메시지 템플릿]")
    print(log.top_templates(a.top).to_string(index=False))
    print("\n[에러 코드]")
    print(log.top_codes(a.top).to_string(index=False))
    b = log.bursts()
    if not b.empty:
        print("\n[ERROR 버스트]")
        print(b.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adcscope", description="대용량 ADC 덤프 & 장비 에러 로그 분석기")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="샘플(더미) ADC 덤프와 로그 생성")
    g.add_argument("--out", default="sample_data")
    g.add_argument("--fs", type=float, default=50_000.0, help="샘플링 주파수 [Hz]")
    g.add_argument("--duration", type=float, default=40.0, help="길이 [s]")
    g.add_argument("--size-mb", type=float, help="파일 크기로 길이 지정 (예: 1024 → 1 GB)")
    g.add_argument("--bits", type=int, default=12)
    g.add_argument("--f0", type=float, default=1234.5, help="입력 정현파 주파수 [Hz]")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--no-log", action="store_true")
    g.set_defaults(func=cmd_generate)

    an = sub.add_parser("analyze", help="ADC 덤프 분석 (+ 로그 상관 분석) 및 리포트 생성")
    an.add_argument("input", help="원시 ADC 바이너리 (.bin). 같은 이름의 .json 메타데이터 사용")
    an.add_argument("--log", help="장비 로그 파일 (.log / .log.gz)")
    an.add_argument("--out", default="report", help="리포트 출력 폴더")
    an.add_argument("--fs", type=float, help="샘플링 주파수 [Hz] (메타데이터 덮어쓰기)")
    an.add_argument("--bits", type=int)
    an.add_argument("--dtype", choices=["int16", "uint16", "int32", "float32"])
    an.add_argument("--unsigned", action="store_true", default=None, help="오프셋 바이너리(unsigned) 코드")
    an.add_argument("--vref", type=float)
    an.add_argument("--start-time", help="캡처 시작 시각 (ISO8601, 로그 상관 분석용)")
    an.add_argument("--spike-k", type=float, default=8.0, help="스파이크 임계값 배수 (σ_robust 단위)")
    an.add_argument("--spike-min-lsb", type=float, default=16.0)
    an.add_argument("--sat-min-run", type=int, default=3)
    an.add_argument("--stuck-min-run", type=int, default=32)
    an.add_argument("--window-ms", type=float, default=50.0, help="글리치-로그 매칭 윈도우 [ms]")
    an.add_argument("--chunk", type=int, default=1 << 20, help="청크 크기 [샘플]")
    an.add_argument("--nfft", type=int, default=1 << 15)
    an.add_argument("--truth", help="정답 JSON (기본: 입력 폴더의 ground_truth.json 이 있으면 사용)")
    an.add_argument("--fail-on-glitch", action="store_true", help="글리치가 있으면 종료코드 1 (CI 게이트용)")
    an.add_argument("-q", "--quiet", action="store_true")
    an.set_defaults(func=cmd_analyze)

    lg = sub.add_parser("logs", help="로그 파일만 요약")
    lg.add_argument("input")
    lg.add_argument("--top", type=int, default=10)
    lg.set_defaults(func=cmd_logs)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
