"""Artifact path resolution: local disk first, then S3 on demand.

This module is the only seam that knows where model artifacts live, which is what
lets the same application run unchanged in three places:

* Colab      -- ``artifacts/`` symlinked to the Google Drive ``01_models`` folder
* Local dev  -- ``artifacts/`` is a real folder containing the extracted models
* AWS EC2    -- ``S3_BUCKET`` is set, artifacts are pulled lazily from S3 (spec 7.2)

Environment variables
---------------------
ARTIFACT_ROOT : local artifact directory (default: ./artifacts)
S3_BUCKET     : if set, artifacts missing locally are downloaded from this bucket
S3_PREFIX     : key prefix inside the bucket (default: nlp-multitask/models)
AWS_REGION    : region for the boto3 client (default: ap-south-1)

On EC2, prefer an attached IAM instance role over static credentials.
"""

from __future__ import annotations

import logging
import os
import pathlib

log = logging.getLogger(__name__)

WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin", "tf_model.h5")

ARTIFACT_ROOT = pathlib.Path(os.environ.get("ARTIFACT_ROOT", "artifacts")).resolve()
S3_BUCKET = os.environ.get("S3_BUCKET") or None
S3_PREFIX = os.environ.get("S3_PREFIX", "nlp-multitask/models")
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")


def artifact_root() -> pathlib.Path:
    return ARTIFACT_ROOT


def storage_backend() -> str:
    """Short description of where artifacts are being read from, for the UI."""
    if S3_BUCKET:
        return f"s3://{S3_BUCKET}/{S3_PREFIX}"
    return f"local: {ARTIFACT_ROOT}"


def _client():
    import boto3  # imported lazily so the app runs without boto3 installed

    return boto3.client("s3", region_name=AWS_REGION)


def _key(rel_path) -> str:
    rel = str(rel_path).replace("\\", "/").strip("/")
    return f"{S3_PREFIX.rstrip('/')}/{rel}"


def exists(rel_path) -> bool:
    """True if the artifact is available locally or in S3. Never raises."""
    if (ARTIFACT_ROOT / rel_path).exists():
        return True
    if not S3_BUCKET:
        return False
    try:
        res = _client().list_objects_v2(
            Bucket=S3_BUCKET, Prefix=_key(rel_path), MaxKeys=1
        )
        return res.get("KeyCount", 0) > 0
    except Exception as exc:  # noqa: BLE001 - an availability probe must not crash the UI
        log.warning("S3 existence check failed for %s: %s", rel_path, exc)
        return False


def dir_has_weights(rel_dir) -> bool:
    """True if a Hugging Face model directory contains an actual weights file.

    Config and tokenizer files alone are not enough -- ``from_pretrained`` needs
    the weights. Several folders in this project contain only the metadata,
    because large uploads to Google Drive never completed.
    """
    return any(exists(f"{str(rel_dir).rstrip('/')}/{name}") for name in WEIGHT_FILENAMES)


def first_dir_with_weights(rel_dirs) -> str | None:
    """Return the first directory in ``rel_dirs`` that holds usable weights."""
    for rel in rel_dirs:
        if dir_has_weights(rel):
            return rel
    return None


def resolve(rel_path) -> str:
    """Local path to a single file, downloading it from S3 if necessary."""
    local = ARTIFACT_ROOT / rel_path
    if local.exists():
        return str(local)
    if not S3_BUCKET:
        raise FileNotFoundError(
            f"Artifact not found: {local}\n"
            "Place the file under ARTIFACT_ROOT, or set S3_BUCKET to fetch it from S3."
        )
    local.parent.mkdir(parents=True, exist_ok=True)
    key = _key(rel_path)
    log.info("Downloading s3://%s/%s -> %s", S3_BUCKET, key, local)
    _client().download_file(S3_BUCKET, key, str(local))
    return str(local)


def resolve_dir(rel_path) -> str:
    """Local directory, downloading every object under the prefix if necessary.

    Used for Hugging Face model folders, which must exist as a real directory
    before ``from_pretrained`` can read them.
    """
    local = ARTIFACT_ROOT / rel_path
    if local.is_dir() and any(local.iterdir()):
        return str(local)
    if not S3_BUCKET:
        raise FileNotFoundError(
            f"Artifact directory not found: {local}\n"
            "Extract the model folder there, or set S3_BUCKET to fetch it from S3."
        )

    client = _client()
    prefix = _key(rel_path).rstrip("/") + "/"
    downloaded = 0
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=S3_BUCKET, Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            dest = local / key[len(prefix) :]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                client.download_file(S3_BUCKET, key, str(dest))
                downloaded += 1

    if downloaded == 0 and not local.is_dir():
        raise FileNotFoundError(f"No S3 objects under s3://{S3_BUCKET}/{prefix}")
    log.info("Downloaded %d objects for %s", downloaded, rel_path)
    return str(local)


def load_json(rel_path):
    """Read a small JSON artifact (label map, config, metrics)."""
    import json

    with open(resolve(rel_path), "r", encoding="utf-8") as handle:
        return json.load(handle)
