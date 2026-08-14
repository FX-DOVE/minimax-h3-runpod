from __future__ import annotations

from pathlib import Path
import uuid

import boto3
from botocore.client import Config

from .config import Settings


class R2Storage:
    def __init__(self, settings: Settings, client=None) -> None:
        self.settings = settings
        self.client = client or boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            config=Config(signature_version="s3v4"),
        )

    def upload_video(self, path: Path, job_id: str) -> tuple[str, str]:
        safe_job_id = "".join(c for c in job_id if c.isalnum() or c in "-_")[:100] or "job"
        name = f"{safe_job_id}-{uuid.uuid4().hex}.mp4"
        prefix = self.settings.s3_key_prefix
        key = f"{prefix}/{name}" if prefix else name
        self.client.upload_file(
            str(path),
            self.settings.s3_bucket,
            key,
            ExtraArgs={"ContentType": "video/mp4"},
        )
        url = self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.settings.s3_bucket, "Key": key},
            ExpiresIn=self.settings.presigned_url_ttl_seconds,
        )
        return key, url


S3Storage = R2Storage
