from __future__ import annotations

from pathlib import Path


def scale_timeseries(
    source: Path,
    destination: Path,
    *,
    timeseries_name: str,
    multiplier: float,
) -> dict[str, float | int | str]:
    """Scale positive values in one SWMM [TIMESERIES] record.

    The source file is never modified. Only records matching
    ``timeseries_name`` inside the [TIMESERIES] section are changed.
    """
    if multiplier <= 0:
        raise ValueError("rainfall multiplier must be positive")

    lines = source.read_text(encoding="utf-8").splitlines()
    output: list[str] = []
    in_timeseries = False
    changed = 0
    original_positive_sum = 0.0
    scaled_positive_sum = 0.0

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("[") and stripped.endswith("]"):
            in_timeseries = stripped.upper() == "[TIMESERIES]"
            output.append(line)
            continue

        if (
            in_timeseries
            and stripped
            and not stripped.startswith(";")
        ):
            tokens = stripped.split()
            if tokens and tokens[0] == timeseries_name and len(tokens) >= 4:
                try:
                    value = float(tokens[-1])
                except ValueError:
                    output.append(line)
                    continue

                if value > 0:
                    scaled = value * multiplier
                    tokens[-1] = f"{scaled:.8g}"
                    line = " ".join(tokens)
                    changed += 1
                    original_positive_sum += value
                    scaled_positive_sum += scaled

        output.append(line)

    if changed == 0:
        raise ValueError(
            f"No positive {timeseries_name!r} records were found in {source}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(output) + "\n", encoding="utf-8")

    return {
        "timeseries_name": timeseries_name,
        "multiplier": float(multiplier),
        "records_changed": int(changed),
        "original_positive_sum": float(original_positive_sum),
        "scaled_positive_sum": float(scaled_positive_sum),
    }
