from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import httpx
import runpod
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import ValidationError

from src.config import get_settings
from src.media import UnsafeMediaURL, download_image
from src.schemas import GenerationInput, GenerationResult
from src.storage import R2Storage
from src.vllm_client import VLLMClient, VLLMGenerationFailed


settings = get_settings()
vllm = VLLMClient(settings)
storage = R2Storage(settings)


def process_job(job: dict, *, generator=vllm, object_storage=storage) -> dict:
    try:
        request = GenerationInput.model_validate(job.get("input", {}))
    except (AttributeError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            details = exc.errors(include_url=False, include_input=False)
        else:
            details = [{"type": "model_type", "msg": "Input must be an object", "loc": []}]
        return {"error": "invalid_input", "details": details}

    job_id = str(job.get("id") or "job")
    Path(settings.work_dir).mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="h3-", dir=settings.work_dir))
    try:
        first_frame = (
            download_image(request.first_frame_url, work_dir / "first-frame", settings)
            if request.first_frame_url
            else None
        )
        last_frame = (
            download_image(request.last_frame_url, work_dir / "last-frame", settings)
            if request.last_frame_url
            else None
        )
        output = generator.generate(
            request,
            work_dir / "output.mp4",
            first_frame=first_frame,
            last_frame=last_frame,
        )
        object_key, video_url = object_storage.upload_video(output, job_id)
        return GenerationResult(
            video_url=video_url,
            object_key=object_key,
            task=request.task,
            duration_seconds=request.duration_seconds,
            aspect_ratio=request.aspect_ratio,
            seed=request.seed,
        ).model_dump()
    except (UnsafeMediaURL, ValueError):
        return {"error": "invalid_media", "message": "A frame image was invalid or unsafe"}
    except VLLMGenerationFailed:
        return {"error": "generation_failed", "message": "MiniMax H3 video generation failed"}
    except httpx.HTTPError:
        return {"error": "upstream_failed", "message": "A frame image request failed"}
    except (BotoCoreError, ClientError):
        return {"error": "storage_failed", "message": "The generated video could not be stored"}
    except Exception:
        return {"error": "internal_error", "message": "The worker encountered an unexpected error"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def handler(job: dict) -> dict:
    return process_job(job)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
