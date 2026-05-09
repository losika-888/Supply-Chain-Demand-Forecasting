from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from supply_chain_ml import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run demand forecast + inventory optimization pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--input", type=str, required=True, help="Input CSV path.")
    args = parser.parse_args()

    summary = run_pipeline(config_path=args.config, input_csv=args.input)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
