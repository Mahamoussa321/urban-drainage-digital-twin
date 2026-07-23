from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ASTLINGEN_BASE_URL = (
    "https://raw.githubusercontent.com/open-toolbox/"
    "SWMM-Astlingen/refs/heads/master"
)

ASTLINGEN_FILES = {
    "Astlingen_SWMM.inp": f"{ASTLINGEN_BASE_URL}/Astlingen_SWMM.inp",
    "1Astlingen_Erft1.txt": f"{ASTLINGEN_BASE_URL}/1Astlingen_Erft1.txt",
    "2Astlingen_Erft2.txt": f"{ASTLINGEN_BASE_URL}/2Astlingen_Erft2.txt",
    "3Astlingen_Erft3.txt": f"{ASTLINGEN_BASE_URL}/3Astlingen_Erft3.txt",
    "4Astlingen_Erft4.txt": f"{ASTLINGEN_BASE_URL}/4Astlingen_Erft4.txt",
    "Readme.txt": f"{ASTLINGEN_BASE_URL}/Readme.txt",
    "EFD_Control.txt": f"{ASTLINGEN_BASE_URL}/EFD_Control.txt",
}


@dataclass(frozen=True)
class DownloadRecord:
    filename: str
    url: str
    sha256: str
    size_bytes: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_one(url: str, destination: Path, retries: int = 4) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "urban-drainage-digital-twin/1.0.0"},
    )
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            if not data:
                raise RuntimeError(f"Downloaded file is empty: {url}")
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(destination)
            return
        except Exception as exc:  # network errors are platform-specific
            last_error = exc
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Could not download {url}: {last_error}")


def download_astlingen(
    destination_dir: Path,
    *,
    overwrite: bool = False,
) -> list[DownloadRecord]:
    """Download the attributed Astlingen benchmark source files.

    Existing nonempty files are retained unless ``overwrite`` is true. A
    provenance JSON file is always regenerated from the files on disk.
    """
    destination_dir.mkdir(parents=True, exist_ok=True)
    records: list[DownloadRecord] = []

    for filename, url in ASTLINGEN_FILES.items():
        destination = destination_dir / filename
        if overwrite or not destination.exists() or destination.stat().st_size == 0:
            _download_one(url, destination)
        records.append(
            DownloadRecord(
                filename=filename,
                url=url,
                sha256=sha256_file(destination),
                size_bytes=destination.stat().st_size,
            )
        )

    provenance = {
        "benchmark": "Astlingen urban drainage benchmark network",
        "repository": "https://github.com/open-toolbox/SWMM-Astlingen",
        "retrieval_note": (
            "The repository requests that the model developers and supervisors "
            "be quoted and mentioned whenever the model is used or disseminated."
        ),
        "authors_as_stated_by_repository": [
            "Congcong Sun",
            "Manfred Schütze",
            "Morten Borup",
            "Luca Vezzaro",
        ],
        "files": [record.__dict__ for record in records],
    }
    (destination_dir / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    return records


def _replace_option(lines: list[str], key: str, value: str) -> None:
    in_options = False
    key_upper = key.upper()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_options = stripped.upper() == "[OPTIONS]"
            continue
        if not in_options or not stripped or stripped.startswith(";"):
            continue
        tokens = stripped.split()
        if tokens and tokens[0].upper() == key_upper:
            prefix = line[: len(line) - len(line.lstrip())]
            lines[index] = f"{prefix}{key} {value}"
            return
    raise ValueError(f"Option {key!r} was not found in the input file")


def _patch_external_timeseries_paths(
    lines: list[str],
    source_dir: Path,
) -> int:
    """Replace Astlingen rainfall file references with absolute paths."""
    changed = 0
    filenames = list(ASTLINGEN_FILES)
    rainfall_names = [name for name in filenames if "Erft" in name]
    for index, line in enumerate(lines):
        for rainfall_name in rainfall_names:
            if rainfall_name.lower() not in line.lower():
                continue
            absolute = (source_dir / rainfall_name).resolve()
            # SWMM accepts quoted paths. Replace any prior path ending in the
            # same rainfall filename while preserving the rest of the record.
            pattern = re.compile(
                rf'(?i)(?:"[^"]*{re.escape(rainfall_name)}"|\S*{re.escape(rainfall_name)})'
            )
            replacement = f'"{absolute}"'
            # Use a callback so Windows backslashes in the replacement path are
            # treated literally instead of as regular-expression escapes.
            updated = pattern.sub(lambda _match: replacement, line)
            if updated != line:
                lines[index] = updated
                changed += 1
            break
    return changed


def prepare_astlingen_input(
    source_input: Path,
    destination_input: Path,
    *,
    start_date: str,
    end_date: str,
    report_step: str = "00:05:00",
    routing_step: str = "0:00:30",
    threads: int = 1,
) -> dict[str, Any]:
    """Create a runnable Astlingen input without modifying the source model."""
    if not source_input.exists():
        raise FileNotFoundError(source_input)
    if threads < 1:
        raise ValueError("threads must be at least one")

    lines = source_input.read_text(encoding="utf-8", errors="replace").splitlines()
    _replace_option(lines, "START_DATE", start_date)
    _replace_option(lines, "REPORT_START_DATE", start_date)
    _replace_option(lines, "END_DATE", end_date)
    _replace_option(lines, "REPORT_STEP", report_step)
    _replace_option(lines, "WET_STEP", report_step)
    _replace_option(lines, "DRY_STEP", report_step)
    _replace_option(lines, "ROUTING_STEP", routing_step)
    _replace_option(lines, "RULE_STEP", report_step)
    _replace_option(lines, "THREADS", str(threads))

    path_changes = _patch_external_timeseries_paths(lines, source_input.parent)
    destination_input.parent.mkdir(parents=True, exist_ok=True)
    destination_input.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = {
        "source_input": str(source_input),
        "prepared_input": str(destination_input),
        "start_date": start_date,
        "end_date": end_date,
        "report_step": report_step,
        "routing_step": routing_step,
        "threads": threads,
        "external_path_records_changed": path_changes,
        "sha256": sha256_file(destination_input),
    }
    (destination_input.parent / "PREPARED_INPUT.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def parse_coordinates(input_file: Path) -> dict[str, tuple[float, float]]:
    """Read the optional SWMM [COORDINATES] section."""
    coordinates: dict[str, tuple[float, float]] = {}
    in_section = False
    for line in input_file.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped.upper() == "[COORDINATES]"
            continue
        if not in_section or not stripped or stripped.startswith(";"):
            continue
        tokens = stripped.split()
        if len(tokens) >= 3:
            try:
                coordinates[tokens[0]] = (float(tokens[1]), float(tokens[2]))
            except ValueError:
                continue
    return coordinates
