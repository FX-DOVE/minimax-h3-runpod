from __future__ import annotations

from pathlib import Path

from src.storage import R2Storage


class FakeS3:
    def __init__(self):
        self.upload = None
        self.presign = None

    def upload_file(self, *args, **kwargs):
        self.upload = (args, kwargs)

    def generate_presigned_url(self, *args, **kwargs):
        self.presign = (args, kwargs)
        return "https://signed.example/video"


def test_upload_uses_sanitized_key_metadata_and_presigned_ttl(settings, tmp_path: Path):
    video = tmp_path / "out.mp4"
    video.write_bytes(b"mp4")
    s3 = FakeS3()
    key, url = R2Storage(settings, s3).upload_video(video, "../../job id!?/x")

    assert key.startswith("generated/videos/jobidx-")
    assert key.endswith(".mp4")
    assert "/../" not in key
    assert s3.upload[0] == (str(video), "videos", key)
    assert s3.upload[1] == {"ExtraArgs": {"ContentType": "video/mp4"}}
    assert s3.presign == (("get_object",), {"Params": {"Bucket": "videos", "Key": key}, "ExpiresIn": 600})
    assert url == "https://signed.example/video"


def test_empty_prefix_and_empty_job_id(settings, tmp_path):
    settings = settings.__class__(**{**settings.__dict__, "s3_key_prefix": ""})
    video = tmp_path / "out.mp4"
    video.write_bytes(b"mp4")
    key, _ = R2Storage(settings, FakeS3()).upload_video(video, "!!!")
    assert key.startswith("job-") and "/" not in key
