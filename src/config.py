from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from urllib.parse import urlparse


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return default


def _required(*names: str) -> str:
    val = _first_env(*names)
    if not val:
        names_str = " / ".join(names)
        raise RuntimeError(f"Missing required environment variable: {names_str}")
    return val


def _positive_int(names: str | tuple[str, ...], default: int) -> int:
    name_tuple = (names,) if isinstance(names, str) else names
    raw = _first_env(*name_tuple, default=str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name_tuple[0]} must be an integer") from exc
    if value <= 0:
        raise RuntimeError(f"{name_tuple[0]} must be positive")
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

        endpoint = _first_env("S3_ENDPOINT_URL", "R2_ENDPOINT_URL") or None
        return cls(
            vllm_base_url=base_url,
            vllm_timeout_seconds=_positive_int("VLLM_TIMEOUT_SECONDS", 1800),
            max_video_bytes=_positive_int(("MAX_VIDEO_BYTES", "OUTPUT_MAX_BYTES"), 1024 * 1024 * 1024),
            max_image_bytes=_positive_int("MAX_IMAGE_BYTES", 20 * 1024 * 1024),
            max_image_pixels=_positive_int("MAX_IMAGE_PIXELS", 50_000_000),
            work_dir=os.getenv("WORK_DIR", "/tmp/minimax-h3-jobs"),
            s3_endpoint_url=endpoint,
            s3_region=_first_env("S3_REGION", "R2_REGION", default="auto"),
            s3_bucket=_required("S3_BUCKET", "R2_BUCKET"),
            s3_access_key_id=_required("S3_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID"),
            s3_secret_access_key=_required("S3_SECRET_ACCESS_KEY", "R2_SECRET_ACCESS_KEY"),
            s3_key_prefix=_first_env("S3_KEY_PREFIX", "R2_KEY_PREFIX", default="minimax-h3").strip("/"),
            presigned_url_ttl_seconds=_positive_int(
                ("PRESIGNED_URL_TTL_SECONDS", "R2_PRESIGN_TTL_SECONDS"), 86400
            ),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
