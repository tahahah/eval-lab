import os
import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


@dataclass(frozen=True)
class LocalStore:
    root: Path

    def get(self, key: str) -> bytes | None:
        try:
            return (self.root / key).read_bytes()
        except FileNotFoundError:
            return None

    def put(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as temp:
            temp.write(data)
            temp.flush()
            try:
                path.hardlink_to(temp.name)
            except FileExistsError:
                if self.get(key) != data:
                    raise ValueError(f"Conflicting object: {key}") from None


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Missing {name}")
    return value


class R2Store:
    def __init__(self, bucket: str):
        self.bucket = bucket
        account = _required_env("R2_ACCOUNT_ID")
        if not re.fullmatch(r"[a-zA-Z0-9-]+", account):
            raise ValueError("Invalid R2_ACCOUNT_ID")
        self.client = boto3.client(
            "s3",
            endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
            region_name="auto",
            aws_access_key_id=_required_env("R2_ACCESS_KEY_ID"),
            aws_secret_access_key=_required_env("R2_SECRET_ACCESS_KEY"),
            config=Config(
                connect_timeout=5,
                read_timeout=30,
                retries={"mode": "standard", "total_max_attempts": 3},
            ),
        )

    def get(self, key: str) -> bytes | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise
        with closing(response["Body"]) as body:
            return body.read()

    def put(self, key: str, data: bytes) -> None:
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, IfNoneMatch="*"
            )
        except ClientError as error:
            if error.response["Error"]["Code"] != "PreconditionFailed":
                raise
            if self.get(key) != data:
                raise ValueError(f"Conflicting object: {key}") from None


def open_store(location: str) -> LocalStore | R2Store:
    if location.startswith("r2://"):
        bucket = location.removeprefix("r2://")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket):
            raise ValueError("Expected r2://bucket")
        return R2Store(bucket)
    if not location or "://" in location or urlsplit(location).scheme:
        raise ValueError("Expected a local path or r2://bucket")
    return LocalStore(Path(location).resolve())
