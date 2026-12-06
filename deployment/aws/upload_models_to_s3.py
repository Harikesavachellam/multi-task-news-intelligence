"""Upload model artifacts to S3 (spec section 7.2).

Run from the training machine, not from the serving instance:

    python deployment/aws/upload_models_to_s3.py --bucket nlp-multitask --dry-run
    python deployment/aws/upload_models_to_s3.py --bucket nlp-multitask

The key layout mirrors the local ``artifacts/`` tree exactly, which is what
lets ``news-intelligence-app/src/paths.py`` resolve the same relative path
either locally or in S3 with no branching at the call site:

    s3://nlp-multitask/nlp-multitask/models/classification/ml/best_model.joblib
    s3://nlp-multitask/nlp-multitask/models/ner/bert/final_model/model.safetensors
    s3://nlp-multitask/nlp-multitask/models/summarization/t5/final_model/...

The prefix defaults to ``nlp-multitask/models`` because that is the default
in ``paths.py``; pass ``--prefix models`` for a shorter layout and set
``S3_PREFIX`` to match on the instance.

Uploads are skipped when the object already exists with the same size,
so re-running after adding one model does not re-send several hundred MB.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "news-intelligence-app" / "artifacts"

# Training leftovers that the app never loads. Optimiser states and RNG
# seeds are the bulk of a checkpoint directory and are useless for serving,
# so excluding them typically halves the upload.
SKIP_NAMES = {
    "optimizer.pt", "rng_state.pth", "scaler.pt", "scheduler.pt",
    "training_args.bin", ".DS_Store",
}
SKIP_SUFFIXES = {".tmp", ".log", ".ipynb_checkpoints"}


def _require_boto3():
    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("pip install boto3") from exc
    return boto3, ClientError


def iter_artifacts(root: Path, include_checkpoints: bool):
    """Yield files worth uploading, as (absolute path, relative path)."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if not include_checkpoints and "checkpoints" in relative.parts:
            continue
        yield path, relative


WEIGHT_NAMES = {"model.safetensors", "pytorch_model.bin", "best_model.pt"}


def warn_on_missing_weights(files, root: Path) -> list[str]:
    """Report any model folder whose upload set contains no weight file.

    This exists because of a real failure in this project: DistilBERT's
    ``final_model/`` holds a config and a tokenizer but no weights -- its
    only weight file lives in ``checkpoints/checkpoint-938``. Running
    without ``--include-checkpoints`` would therefore publish a model the
    app cannot load, and the app would fall back silently. A warning here
    is cheaper than finding out from a demo that will not start.
    """
    selected = {relative.as_posix() for _, relative in files}
    problems = []

    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            relative = model_dir.relative_to(root).as_posix()

            on_disk = any(
                path.name in WEIGHT_NAMES or path.suffix == ".joblib"
                for path in model_dir.rglob("*") if path.is_file()
            )
            if not on_disk:
                continue        # nothing to lose; weights were never saved

            being_sent = any(
                key.startswith(relative + "/")
                and (key.rsplit("/", 1)[-1] in WEIGHT_NAMES
                     or key.endswith(".joblib"))
                for key in selected
            )
            if not being_sent:
                problems.append(relative)

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=os.getenv("S3_BUCKET"),
                        help="target bucket (or set S3_BUCKET)")
    parser.add_argument("--prefix",
                        default=os.getenv("S3_PREFIX",
                                          "nlp-multitask/models"))
    parser.add_argument("--artifacts", default=str(ARTIFACT_DIR))
    parser.add_argument("--include-checkpoints", action="store_true",
                        help="also upload intermediate checkpoint folders")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would be uploaded and stop")
    args = parser.parse_args(argv)

    if not args.bucket:
        print("No bucket. Pass --bucket or set S3_BUCKET.", file=sys.stderr)
        return 2

    root = Path(args.artifacts)
    if not root.is_dir():
        print(f"{root} does not exist.", file=sys.stderr)
        return 2

    files = list(iter_artifacts(root, args.include_checkpoints))
    total = sum(path.stat().st_size for path, _ in files)
    print(f"{len(files)} files, {total / 1e6:,.0f} MB")
    print(f"destination s3://{args.bucket}/{args.prefix.rstrip('/')}/\n")

    problems = warn_on_missing_weights(files, root)
    if problems:
        print("WARNING: these models have weights on disk that this run "
              "would NOT upload:")
        for name in problems:
            print(f"  {name}")
        print("Their weights sit under checkpoints/. Re-run with "
              "--include-checkpoints, or the app will not load them "
              "from S3.")


    if args.dry_run:
        for path, relative in files:
            print(f"  {relative.as_posix():70s} "
                  f"{path.stat().st_size / 1e6:8.1f} MB")
        print("\nDry run, nothing uploaded.")
        return 0

    boto3, ClientError = _require_boto3()
    client = boto3.client("s3")

    uploaded = skipped = 0
    for path, relative in files:
        key = f"{args.prefix.rstrip('/')}/{relative.as_posix()}"
        size = path.stat().st_size

        try:
            head = client.head_object(Bucket=args.bucket, Key=key)
            if head["ContentLength"] == size:
                skipped += 1
                continue
        except ClientError as exc:
            # 404 just means it is not there yet. Anything else -- no such
            # bucket, access denied -- is a real problem worth surfacing
            # now rather than failing on every one of 85 files.
            if exc.response["Error"]["Code"] not in ("404", "NoSuchKey",
                                                     "403"):
                raise
            if exc.response["Error"]["Code"] == "403":
                print(f"Access denied on s3://{args.bucket}/{key}. Check the "
                      f"credentials and bucket policy.", file=sys.stderr)
                return 1

        print(f"  uploading {relative.as_posix()} ({size / 1e6:.1f} MB)")
        client.upload_file(str(path), args.bucket, key)
        uploaded += 1

    print(f"\n{uploaded} uploaded, {skipped} already present and identical.")
    print(
        "On the instance set:\n"
        f"  S3_BUCKET={args.bucket}\n"
        f"  S3_PREFIX={args.prefix.rstrip('/')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
