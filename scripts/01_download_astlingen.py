from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.swmm.astlingen import download_astlingen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text())
    destination = ROOT / config["paths"]["source_dir"]
    records = download_astlingen(destination, overwrite=args.overwrite)
    result = {
        "status": "passed",
        "destination": str(destination),
        "n_files": len(records),
        "files": [record.__dict__ for record in records],
    }
    print(json.dumps(result, indent=2))
    print("ASTLINGEN DOWNLOAD PASSED")


if __name__ == "__main__":
    main()
