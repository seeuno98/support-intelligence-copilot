from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.api.app import build_service
from src.core.config import Settings
from src.evaluation.metrics import evaluate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = evaluate_dataset(args.dataset, build_service(Settings.from_env()))
    rendered = json.dumps(metrics, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
