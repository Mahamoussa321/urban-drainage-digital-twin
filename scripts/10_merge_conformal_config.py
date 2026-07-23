from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def _load_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a YAML mapping in {path}, got {type(payload).__name__}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge the multi-horizon study config with the conditional-conformal configuration."
    )
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--addon", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    merged = _load_mapping(args.base)
    merged.update(_load_mapping(args.addon))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(merged, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Merged configuration written to: {args.output}")


if __name__ == "__main__":
    main()
