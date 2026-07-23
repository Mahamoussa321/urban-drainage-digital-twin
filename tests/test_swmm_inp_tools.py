from __future__ import annotations

from pathlib import Path

import pytest

from urban_drainage_dt.swmm.inp_tools import scale_timeseries


def test_scale_timeseries_changes_only_positive_target_records(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.inp"
    destination = tmp_path / "scaled.inp"
    source.write_text(
        "\n".join(
            [
                "[TITLE]",
                "TS1 1/1/2000 0:00 99",
                "[TIMESERIES]",
                "TS1 1/1/2000 0:00 0",
                "TS1 1/1/2000 1:00 1.5",
                "TS2 1/1/2000 1:00 7",
                "[REPORT]",
                "NODES ALL",
            ]
        )
        + "\n"
    )

    audit = scale_timeseries(
        source,
        destination,
        timeseries_name="TS1",
        multiplier=2.0,
    )

    scaled = destination.read_text()
    assert "TS1 1/1/2000 1:00 3" in scaled
    assert "TS1 1/1/2000 0:00 0" in scaled
    assert "TS2 1/1/2000 1:00 7" in scaled
    assert "TS1 1/1/2000 0:00 99" in scaled
    assert audit["records_changed"] == 1
    assert audit["scaled_positive_sum"] == pytest.approx(3.0)


def test_scale_timeseries_rejects_nonpositive_multiplier(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.inp"
    source.write_text("[TIMESERIES]\nTS1 1/1/2000 1:00 1\n")

    with pytest.raises(ValueError):
        scale_timeseries(
            source,
            tmp_path / "out.inp",
            timeseries_name="TS1",
            multiplier=0.0,
        )
