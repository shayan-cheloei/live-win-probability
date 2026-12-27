"""Minimal S3 download helper for the streaming services."""

from __future__ import annotations

import os
from pathlib import Path


def download(uri: str, dest: Path) -> Path:
    import boto3   # only needed when reading from S3

    bucket, _, key = uri.removeprefix("s3://").partition("/")
    if not bucket or not key:
        raise ValueError(f"not an s3://bucket/key URI: {uri}")
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "eu-central-1"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    boto3.client("s3", region_name=region).download_file(bucket, key, str(tmp))
    tmp.replace(dest)   # never leave a half-downloaded file in the cache
    return dest
