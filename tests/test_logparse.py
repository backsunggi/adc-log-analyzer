import gzip

import numpy as np

from adcscope.logparse import correlate, parse_log, parse_ts, template

LOG = """\
2026-11-20 14:00:00.000 [INFO] SYS: acquisition start
2026-11-20 14:00:01.002 [ERROR] SPI1: CRC mismatch frame=1201 code=0x13
2026-11-20T14:00:02,500 WARN PWR VDD droop 3.12V
garbage line without timestamp
2026-11-20 14:00:03 ERR i2c0 NACK addr=0x48 err=-121
2026-11-20 14:00:04.000 [ERROR] SPI1: CRC mismatch frame=1999 code=0x13
"""


def test_parse_ts_variants():
    assert parse_ts("2026-11-20 14:00:01.5").microsecond == 500_000
    assert parse_ts("2026-11-20T14:00:01,123").microsecond == 123_000


def test_template_masks_numbers():
    assert template("CRC mismatch frame=12 code=0x13") == "CRC mismatch frame=# code=#"


def test_parse_log_counts(tmp_path):
    p = tmp_path / "d.log"
    p.write_text(LOG)
    s = parse_log(p)
    assert s.total_lines == 6 and s.parsed_lines == 5 and s.malformed_lines == 1
    assert s.level_counts["ERROR"] == 3 and s.level_counts["WARN"] == 1
    top = s.top_templates(1).iloc[0]
    assert top["template"] == "CRC mismatch frame=# code=#" and top["count"] == 2
    assert set(s.records["code"].dropna()) == {"0x13", "-121"}


def test_gzip_log(tmp_path):
    p = tmp_path / "d.log.gz"
    with gzip.open(p, "wt") as fh:
        fh.write(LOG)
    assert parse_log(p).parsed_lines == 5


def test_correlate_matches_nearby_errors(tmp_path):
    p = tmp_path / "d.log"
    p.write_text(LOG)
    s = parse_log(p)
    t0 = parse_ts("2026-11-20 14:00:00").timestamp()
    glitches = np.array([t0 + 1.0, t0 + 4.01, t0 + 10.0])  # 2개는 에러 근처, 1개는 아님
    c = correlate(glitches, s, window_s=0.05)
    assert c["matched_glitches"] == 2
    assert c["top_matched"][0]["template"].startswith("CRC mismatch")
    assert c["baseline_ratio"] < c["match_ratio"]
