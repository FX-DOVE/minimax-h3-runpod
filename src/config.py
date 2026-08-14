from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from urllib.parse import urlparse


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class Settings:
    vllm_base_url: str
    vllm_timeout_seconds: int
    max_video_bytes: int
    max_image_bytes: int
    max_image_pixels: int
    work_dir: str
    s3_endpoint_url: str | None
    s3_region: str
    s3_bucket: str
    s3_access_key_id: str
    s3_secret_access_key: str
    s3_key_prefix: str
    presigned_url_ttl_seconds: int

    @classmethod
    def from_env(cls) -> "Settings":
        base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8091").strip().rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise RuntimeError("VLLM_BASE_URL must be an HTTP(S) URL")

        endpoint = os.getenv("S3_ENDPOINT_URL", "").strip() or None
        return cls(
            vllm_base_url=base_url,
            vllm_timeout_seconds=_positive_int("VLLM_TIMEOUT_SECONDS", 1800),
            max_video_bytes=_positive_int("MAX_VIDEO_BYTES", 1024 * 1024 * 1024),
            max_image_bytes=_positive_int("MAX_IMAGE_BYTES", 20 * 1024 * 1024),
            max_image_pixels=_positive_int("MAX_IMAGE_PIXELS", 50_000_000),
            work_dir=os.getenv("WORK_DIR", "/tmp/minimax-h3-jobs"),
            s3_endpoint_url=endpoint,
            s3_region=os.getenv("S3_REGION", "auto"),
            s3_bucket=_required("S3_BUCKET"),
            s3_access_key_id=_required("S3_ACCESS_KEY_ID"),
            s3_secret_access_key=_required("S3_SECRET_ACCESS_KEY"),
            s3_key_prefix=os.getenv("S3_KEY_PREFIX", "minimax-h3").strip("/"),
            presigned_url_ttl_seconds=_positive_int("PRESIGNED_URL_TTL_SECONDS", 86400),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
