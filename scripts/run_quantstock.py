#!/usr/bin/env python3
"""Utility helpers to run tasks from the QuantStock repository.

This script clones (or updates) MXGao-A/QuantStock and exposes a minimal
interface focused on the dataset download pipeline.  The original repository
contains a large collection of modelling code, but the data preparation step is
what users usually need before experimenting with the rest of the project.

Example usage (download a tiny DOW30 subset):

    python scripts/run_quantstock.py download-data \
        --datasets DOW30 \
        --ticker-overrides DOW30:AAPL,MSFT \
        --start 2020-01-01 --end 2020-12-31

The download uses the original preprocessing code, so any missing dependencies
reported by QuantStock have to be installed by the caller.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

DEFAULT_REPO_URL = "https://github.com/MXGao-A/QuantStock.git"
DEFAULT_BRANCH = "main"
DEFAULT_REPO_DIR = Path(".external/QuantStock")


class QuantStockError(RuntimeError):
    """Raised when the QuantStock helper cannot finish an operation."""


def run_command(command: Sequence[str], cwd: Path | None = None) -> None:
    """Execute *command* raising QuantStockError if it fails."""
    try:
        subprocess.run(command, cwd=cwd, check=True)
    except subprocess.CalledProcessError as exc:  # pragma: no cover - runtime guard
        raise QuantStockError(
            f"Command {' '.join(command)} failed with exit code {exc.returncode}"
        ) from exc


def ensure_repo(repo_url: str, branch: str, repo_dir: Path, skip_pull: bool) -> Path:
    """Clone *repo_url* into *repo_dir* if necessary and ensure *branch* is ready."""
    repo_dir = repo_dir.expanduser().resolve()
    if repo_dir.exists():
        if not (repo_dir / ".git").exists():
            raise QuantStockError(
                f"{repo_dir} already exists but is not a git repository; "
                "remove it or pick a different --repo-dir"
            )
        if not skip_pull:
            run_command(["git", "fetch", "origin", branch], cwd=repo_dir)
            run_command(["git", "checkout", branch], cwd=repo_dir)
            run_command(["git", "pull", "origin", branch], cwd=repo_dir)
    else:
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                branch,
                repo_url,
                str(repo_dir),
            ]
        )
    return repo_dir


def load_module(module_name: str, file_path: Path):
    """Load a module from *file_path* under the given *module_name*."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise QuantStockError(f"Could not load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def ensure_utils_module(repo_path: Path):
    """QuantStock expects a ``utils`` module with a ``get_attr`` helper."""
    utils_module = load_module("utils", repo_path / "utils" / "__init__.py")

    if not hasattr(utils_module, "get_attr"):
        def get_attr(obj, name, default=None):
            if obj is None:
                return default
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        utils_module.get_attr = get_attr  # type: ignore[attr-defined]

    return utils_module


def prepare_environment(
    repo_path: Path, output_dir: Path | None, start: str | None, end: str | None
):
    """Load modules that QuantStock expects to find via absolute imports."""
    ensure_utils_module(repo_path)
    config_module = load_module("config", repo_path / "config.py")
    if output_dir is not None:
        config_module.DATA_SAVE_DIR = str(output_dir)
    if start:
        config_module.TRAIN_START_DATE = start
        config_module.EVAL_START_DATE = start
        config_module.TEST_START_DATE = start
    if end:
        config_module.TRAIN_END_DATE = end
        config_module.EVAL_END_DATE = end
        config_module.TEST_END_DATE = end

    tickers_module = load_module("config_tickers", repo_path / "config_tickers.py")

    return config_module, tickers_module


DATASET_ATTRS: Dict[str, str] = {
    "DOW30": "DOW_30_TICKER",
    "NASQ100": "NAS_100_TICKER",
    "SSE50": "SSE_50_TICKER",
}


def normalise_dataset_name(name: str) -> str:
    name = name.strip().upper()
    if name not in DATASET_ATTRS:
        raise QuantStockError(
            f"Unknown dataset '{name}'. Supported values: {', '.join(DATASET_ATTRS)}"
        )
    return name


def parse_ticker_overrides(raw: Iterable[str]) -> Dict[str, List[str]]:
    overrides: Dict[str, List[str]] = {}
    for entry in raw:
        if ":" not in entry:
            raise QuantStockError(
                "Ticker overrides must use the DATASET:TICKER1,TICKER2 format"
            )
        dataset_raw, tickers_raw = entry.split(":", 1)
        dataset = normalise_dataset_name(dataset_raw)
        tickers = [ticker.strip() for ticker in tickers_raw.split(",") if ticker.strip()]
        if not tickers:
            raise QuantStockError(f"No tickers provided for dataset {dataset}")
        overrides[dataset] = tickers
    return overrides


def run_download(
    repo_dir: Path,
    datasets: Sequence[str],
    start: str | None,
    end: str | None,
    split: Sequence[float] | None,
    output_dir: Path | None,
    overrides: Dict[str, List[str]],
) -> None:
    repo_path = repo_dir.resolve()
    sys.path.insert(0, str(repo_path))

    config_module, tickers_module = prepare_environment(repo_path, output_dir, start, end)

    try:
        yahoo_module = load_module("YahooFinance", repo_path / "YahooFinance.py")
    except QuantStockError as exc:
        raise QuantStockError(
            f"Failed to import YahooFinance from {repo_path}: {exc}.\n"
            "Ensure all QuantStock dependencies are installed (tqdm, scikit-learn, etc.)."
        ) from exc

    preprocessor_cls = getattr(yahoo_module, "YfinancePreprocessor")
    data_dict = getattr(yahoo_module, "data_dict")

    split_config = list(split) if split else None

    for dataset_name in datasets:
        dataset = normalise_dataset_name(dataset_name)
        attr_name = DATASET_ATTRS[dataset]
        tickers = overrides.get(dataset) or list(getattr(tickers_module, attr_name))
        data_dict[dataset] = tickers

        kwargs = {
            "train_valid_test_portion": split_config or [0.8, 0.1, 0.1],
            "data_path": str(output_dir or Path(config_module.DATA_SAVE_DIR)),
        }
        if start:
            kwargs["start_date"] = start
        if end:
            kwargs["end_date"] = end

        preprocessor = preprocessor_cls(dataset_name=dataset, **kwargs)
        print(f"Downloading data for {dataset} ({len(tickers)} tickers)...")
        try:
            preprocessor.run()
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime guard
            raise QuantStockError(
                "QuantStock reported a missing dependency: "
                f"{exc.name}. Install it with pip and re-run the command."
            ) from exc
        print(
            f"Finished dataset {dataset}. Files are stored in {preprocessor.dataset_path}."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run selected tasks from the MXGao-A/QuantStock repository",
    )
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="QuantStock git URL")
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help="Branch to checkout")
    parser.add_argument(
        "--repo-dir",
        default=str(DEFAULT_REPO_DIR),
        help="Where the QuantStock repository should live",
    )
    parser.add_argument(
        "--skip-pull",
        action="store_true",
        help="Do not fetch/pull when the repository already exists",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser(
        "download-data", help="Download datasets using QuantStock's preprocessing"
    )
    download_parser.add_argument(
        "--datasets",
        default="DOW30",
        help="Comma separated list of dataset names (DOW30,NASQ100,SSE50)",
    )
    download_parser.add_argument("--start", help="Override the start date (YYYY-MM-DD)")
    download_parser.add_argument("--end", help="Override the end date (YYYY-MM-DD)")
    download_parser.add_argument(
        "--split",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VALID", "TEST"),
        help="Train/valid/test split fractions",
    )
    download_parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination directory for the processed datasets",
    )
    download_parser.add_argument(
        "--ticker-overrides",
        nargs="*",
        default=[],
        metavar="DATASET:TICKER1,TICKER2",
        help="Restrict the tickers downloaded for a dataset",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    repo_dir = ensure_repo(args.repo_url, args.branch, Path(args.repo_dir), args.skip_pull)

    if args.command == "download-data":
        datasets = [dataset for dataset in args.datasets.split(",") if dataset]
        overrides = parse_ticker_overrides(args.ticker_overrides)
        run_download(
            repo_dir,
            datasets,
            args.start,
            args.end,
            args.split,
            args.output_dir,
            overrides,
        )
    else:  # pragma: no cover - defensive
        parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
