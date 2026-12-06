"""Load the PENS CSV, clean it, and build disjoint train/val/test splits.

The split is the single most important piece of bookkeeping in the project:
every metric reported for every one of the nine models must come from the
same held-out test set, or the comparison table is meaningless. So the splits
are computed once, written to disk, and read back by every training script --
never recomputed inside a model file.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from pipeline import config
from pipeline.data.cleaning import clean_text


def load_raw(csv_path=None, nrows: int | None = None) -> pd.DataFrame:
    """Read the raw CSV with no cleaning applied.

    ``nrows`` is for development: it lets you exercise the whole pipeline on
    5,000 rows in seconds before committing to a full run.
    """
    path = csv_path or config.RAW_CSV
    frame = pd.read_csv(path, nrows=nrows)

    missing = [
        column
        for column in (config.COL_ID, config.COL_CATEGORY,
                       config.COL_HEADLINE, config.COL_BODY)
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(
            f"{path} is missing required column(s): {missing}. "
            f"Found: {list(frame.columns)}"
        )
    return frame


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean text columns and drop unusable rows.

    Returns the cleaned frame and a dictionary recording how many rows each
    filter removed, so the report can state exactly how 113k raw rows became
    the final corpus instead of just asserting a number.
    """
    report = {"rows_in": len(frame)}

    frame = frame.copy()
    frame["body_clean"] = frame[config.COL_BODY].map(clean_text)
    frame["headline_clean"] = frame[config.COL_HEADLINE].map(clean_text)
    frame["category"] = (
        frame[config.COL_CATEGORY].astype(str).str.strip().str.lower()
    )

    before = len(frame)
    frame = frame[frame["category"].ne("") & frame["category"].ne("nan")]
    report["dropped_missing_category"] = before - len(frame)

    before = len(frame)
    frame = frame[frame["body_clean"].str.len() >= config.MIN_BODY_CHARS]
    report["dropped_short_body"] = before - len(frame)

    before = len(frame)
    frame = frame[
        frame["headline_clean"].str.len() >= config.MIN_HEADLINE_CHARS
    ]
    report["dropped_short_headline"] = before - len(frame)

    # Duplicate bodies are common in news feeds (syndicated copy). Leaving
    # them in would let the same article sit in both train and test, which
    # inflates every score.
    before = len(frame)
    frame = frame.drop_duplicates(subset=["body_clean"], keep="first")
    report["dropped_duplicate_body"] = before - len(frame)

    report["rows_out"] = len(frame)
    return frame.reset_index(drop=True), report


def build_splits(
    frame: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Stratified 80/10/10 split, disjoint by row.

    Stratifying on category matters here because PENS is heavily imbalanced
    -- ``news`` has tens of thousands of articles and ``kids`` has a few
    dozen. A plain random split can leave a rare class absent from the test
    set entirely, which makes its reported F1 undefined.

    Classes with fewer than three members cannot be stratified across three
    splits, so they are assigned to train and the shortfall is recorded.
    """
    rng_frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_parts, val_parts, test_parts = [], [], []
    for _, group in rng_frame.groupby("category", sort=True):
        count = len(group)
        if count < 3:
            train_parts.append(group)
            continue
        n_test = max(1, int(round(count * config.TEST_FRACTION)))
        n_val = max(1, int(round(count * config.VAL_FRACTION)))
        test_parts.append(group.iloc[:n_test])
        val_parts.append(group.iloc[n_test:n_test + n_val])
        train_parts.append(group.iloc[n_test + n_val:])

    splits = {
        "train": pd.concat(train_parts),
        "val": pd.concat(val_parts),
        "test": pd.concat(test_parts),
    }
    for name, part in splits.items():
        splits[name] = part.sample(
            frac=1.0, random_state=seed
        ).reset_index(drop=True)

    _assert_disjoint(splits)
    return splits


def _assert_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    """Fail loudly if any article appears in more than one split."""
    seen: set[str] = set()
    for name, part in splits.items():
        ids = set(part[config.COL_ID])
        overlap = seen & ids
        if overlap:
            raise AssertionError(
                f"split '{name}' shares {len(overlap)} article id(s) with an "
                f"earlier split, e.g. {sorted(overlap)[:3]}"
            )
        seen |= ids


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Write each split to ``outputs/splits/<name>.parquet``."""
    config.ensure_output_dirs()
    keep = [
        config.COL_ID, "category", "headline_clean", "body_clean",
        config.COL_TOPIC,
    ]
    for name, part in splits.items():
        columns = [c for c in keep if c in part.columns]
        destination = config.SPLIT_DIR / f"{name}.parquet"
        try:
            part[columns].to_parquet(destination, index=False)
        except (ImportError, ValueError):
            # Parquet needs pyarrow. CSV is slower but always available, and
            # a missing optional dependency should not stop the pipeline.
            destination = destination.with_suffix(".csv")
            part[columns].to_csv(destination, index=False)
        print(f"  wrote {destination.name}: {len(part):,} rows")


def load_splits() -> dict[str, pd.DataFrame]:
    """Read the splits written by ``save_splits``."""
    splits = {}
    for name in ("train", "val", "test"):
        parquet = config.SPLIT_DIR / f"{name}.parquet"
        csv = config.SPLIT_DIR / f"{name}.csv"
        if parquet.exists():
            splits[name] = pd.read_parquet(parquet)
        elif csv.exists():
            splits[name] = pd.read_csv(csv)
        else:
            raise FileNotFoundError(
                f"No split file for '{name}'. Run:  "
                f"python -m pipeline.data.dataset"
            )
    return splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=None, help="path to the PENS CSV")
    parser.add_argument("--nrows", type=int, default=None,
                        help="read only the first N rows (development)")
    args = parser.parse_args(argv)

    print(f"Reading {args.csv or config.RAW_CSV}")
    raw = load_raw(args.csv, nrows=args.nrows)
    print(f"  {len(raw):,} raw rows")

    cleaned, report = clean_frame(raw)
    print("Cleaning report:")
    for key, value in report.items():
        print(f"  {key:28s} {value:,}")

    splits = build_splits(cleaned)
    print("Splits:")
    save_splits(splits)

    config.ensure_output_dirs()
    summary = {
        "cleaning": report,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "n_categories": int(cleaned["category"].nunique()),
        "seed": config.RANDOM_SEED,
    }
    summary_path = config.REPORT_DIR / "data_preparation.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
