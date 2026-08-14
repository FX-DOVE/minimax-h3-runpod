from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# handler constructs its clients at import time.
_ENV = {
    "S3_BUCKET": "test-bucket",
    "S3_ACCESS_KEY_ID": "test-access-key",
    "S3_SECRET_ACCESS_KEY": "test-secret-key",
    "AWS_EC2_METADATA_DISABLED": "true",
}
for key, value in _ENV.items():
    import os

    os.environ.setdefault(key, value)

from src.config import Settings  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        vllm_base_url="https://vllm.example.test",
        vllm_timeout_seconds=30,
        max_video_bytes=1024,
        max_image_bytes=1024,
        max_image_pixels=1_000_000,
        work_dir=str(tmp_path / "work"),
        s3_endpoint_url="https://account.r2.cloudflarestorage.com",
        s3_region="auto",
        s3_bucket="videos",
        s3_access_key_id="access",
        s3_secret_access_key="secret",
        s3_key_prefix="generated/videos",
        presigned_url_ttl_seconds=600,
    )
