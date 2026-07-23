from __future__ import annotations

import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_clean_release_has_one_root_runner() -> None:
    runners = sorted(path.name for path in ROOT.glob("RUN_*.ps1"))
    assert runners == ["RUN_ALL_REPRODUCTION.ps1"]


def test_release_version_is_consistent() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "1.0.0"
    init_text = (ROOT / "src/urban_drainage_dt/__init__.py").read_text(
        encoding="utf-8"
    )
    assert '__version__ = "1.0.0"' in init_text


def test_no_historical_patch_files_are_in_root() -> None:
    forbidden_prefixes = ("APPLY_", "SHA256SUMS_v0_", "VALIDATION_v0_")
    names = [path.name for path in ROOT.iterdir()]
    assert not [name for name in names if name.startswith(forbidden_prefixes)]
