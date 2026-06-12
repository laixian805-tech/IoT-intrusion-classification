from __future__ import annotations

import argparse
from pathlib import Path

from .models import available_model_names
from .pipeline import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run IoT multiclass experiments.")
    parser.add_argument("--dataset-path", type=Path, required=True, help="CSV file or dataset directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for experiment outputs.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=available_model_names(),
        help="Model names to run.",
    )
    parser.add_argument("--target-column", default="coarse_label")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--per-class-limit", type=int, default=None)
    parser.add_argument("--group-name", default="team")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_experiment(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        models_to_run=args.models,
        target_column=args.target_column,
        test_size=args.test_size,
        random_state=args.random_state,
        per_class_limit=args.per_class_limit,
        group_name=args.group_name,
    )


if __name__ == "__main__":
    main()
