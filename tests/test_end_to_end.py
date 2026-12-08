import json

from adcscope.cli import main


def test_generate_and_analyze(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "report"
    assert main(["generate", "--out", str(data), "--duration", "20", "--seed", "3"]) == 0
    rc = main(["analyze", str(data / "adc_capture.bin"), "--log", str(data / "device.log"),
               "--out", str(out), "--chunk", "262144", "-q"])
    assert rc == 0
    for name in ["report.md", "report.html", "summary.json", "glitches.csv", "figures/spectrum.png"]:
        assert (out / name).exists(), name

    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for kind, ev in s["evaluation_vs_ground_truth"].items():
        if ev["truth"]:
            assert ev["recall"] == 1.0, kind
            assert ev["precision"] == 1.0, kind
    assert s["correlation"]["match_ratio"] > 2 * s["correlation"]["baseline_ratio"]
    assert 9.0 < s["spectrum"]["glitch_free"]["enob_bits"] < 10.5


def test_fail_on_glitch_exit_code(tmp_path):
    data = tmp_path / "d"
    main(["generate", "--out", str(data), "--duration", "2", "--no-log"])
    rc = main(["analyze", str(data / "adc_capture.bin"), "--out", str(tmp_path / "r"), "-q", "--fail-on-glitch"])
    assert rc == 1


def test_missing_metadata_requires_fs(tmp_path, capsys):
    raw = tmp_path / "x.bin"
    raw.write_bytes(b"\x00\x00" * 1000)
    assert main(["analyze", str(raw), "--out", str(tmp_path / "r"), "-q"]) == 2
    assert "--fs" in capsys.readouterr().err
