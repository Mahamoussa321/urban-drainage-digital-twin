from __future__ import annotations

from pathlib import Path, PureWindowsPath

from urban_drainage_dt.swmm.astlingen import (
    _patch_external_timeseries_paths,
    prepare_astlingen_input,
)


def test_prepare_astlingen_input_changes_dates_and_paths(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    for index in range(1, 5):
        (source_dir / f"{index}Astlingen_Erft{index}.txt").write_text(
            "x", encoding="utf-8"
        )
    source = source_dir / "Astlingen_SWMM.inp"
    source.write_text(
        """[OPTIONS]
START_DATE 01/01/2000
REPORT_START_DATE 01/01/2000
END_DATE 12/31/2000
REPORT_STEP 00:05:00
WET_STEP 00:05:00
DRY_STEP 00:05:00
ROUTING_STEP 0:00:30
RULE_STEP 00:05:00
THREADS 1
[TIMESERIES]
rain1 FILE 1Astlingen_Erft1.txt
rain2 FILE 2Astlingen_Erft2.txt
rain3 FILE 3Astlingen_Erft3.txt
rain4 FILE 4Astlingen_Erft4.txt
""",
        encoding="utf-8",
    )
    destination = tmp_path / "prepared.inp"
    result = prepare_astlingen_input(
        source,
        destination,
        start_date="01/01/2000",
        end_date="03/31/2000",
    )
    text = destination.read_text(encoding="utf-8")
    assert "END_DATE 03/31/2000" in text
    assert str((source_dir / "1Astlingen_Erft1.txt").resolve()) in text
    assert result["external_path_records_changed"] == 4


def test_external_path_patch_treats_windows_backslashes_literally(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Regression test for ``re.error: bad escape \\M`` on Windows."""
    rainfall_name = "1Astlingen_Erft1.txt"
    windows_source = PureWindowsPath(r"D:\Benchmark\astlingen\source")

    def fake_resolve(_path: Path) -> PureWindowsPath:
        return windows_source / rainfall_name

    # Patch the concrete pathlib class used by tmp_path on the current OS.
    monkeypatch.setattr(type(tmp_path), "resolve", fake_resolve)

    lines = [f"rain1 FILE {rainfall_name}"]
    changed = _patch_external_timeseries_paths(lines, tmp_path)

    assert changed == 1
    assert lines == [
        r'rain1 FILE "D:\Benchmark\astlingen\source\1Astlingen_Erft1.txt"'
    ]
