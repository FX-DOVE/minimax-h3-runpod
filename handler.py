from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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
_vllm_process = None


def ensure_vllm_running() -> bool:
    global _vllm_process
    health_url = f"{settings.vllm_base_url}/health"
    try:
        r = httpx.get(health_url, timeout=3.0)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    print("[handler] vLLM is not running yet. Preparing models and launching vLLM-Omni...", flush=True)
    prep_script = Path("/app/scripts/prepare_models.sh")
    if prep_script.is_file():
        print("[handler] Running prepare_models.sh to ensure model is cached...", flush=True)
        subprocess.run(["bash", str(prep_script)], check=True)

    model_dir = os.getenv("MODEL_DIR", "/runpod-volume/models/MiniMax-H3/FL2VA")
    vllm_host = os.getenv("VLLM_HOST", "127.0.0.1")
    vllm_port = os.getenv("VLLM_PORT", "8091")
    diff_attn = os.getenv("DIFFUSION_ATTENTION_BACKEND", "FLASH_ATTN")

    cmd = [
        "vllm", "serve", model_dir,
        "--omni",
        "--host", vllm_host,
        "--port", vllm_port,
        "--trust-remote-code",
        "--task-type", "fl2va",
        "--num-gpus", "1",
        "--tensor-parallel-size", "1",
        "--text-encoder-tp-size", "1",
        "--usp", "1",
        "--ring", "1",
        "--vae-patch-parallel-size", "1",
        "--vae-parallel-mode", "tile",
        "--vae-use-tiling",
        "--enable-cpu-offload",
        "--diffusion-attention-backend", diff_attn
    ]
    print(f"[handler] Spawning vLLM: {' '.join(cmd)}", flush=True)
    log_path = Path("/tmp/vllm.log")
    vllm_log_file = open(log_path, "w", buffering=1, encoding="utf-8")
    _vllm_process = subprocess.Popen(
        cmd,
        stdout=vllm_log_file,
        stderr=subprocess.STDOUT
    )

    deadline = time.time() + 1800
    while time.time() < deadline:
        try:
            r = httpx.get(health_url, timeout=3.0)
            if r.status_code == 200:
                print("[handler] vLLM is now healthy and ready to serve requests!", flush=True)
                return True
        except Exception:
            pass
        if _vllm_process and _vllm_process.poll() is not None:
            vllm_log_file.flush()
            log_tail = ""
            if log_path.is_file():
                try:
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    log_tail = "\n".join(lines[-40:])
                except Exception:
                    pass
            raise RuntimeError(f"vLLM exited with code {_vllm_process.returncode}:\n{log_tail}")
        time.sleep(3)
    raise TimeoutError("vLLM failed to become ready within timeout")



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
    print(f"[handler] Processing job {job_id}...", flush=True)

    try:
        ensure_vllm_running()
    except Exception as exc:
        print(f"[handler] Failed to ensure vLLM: {exc}", flush=True)
        return {"error": "vllm_init_failed", "message": str(exc)}

    work_dir = None
    try:
        Path(settings.work_dir).mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="h3-", dir=settings.work_dir))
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
    except Exception as exc:
        print(f"[handler] Unexpected error: {exc}", flush=True)
        return {"error": "internal_error", "message": str(exc)}
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


def handler(job: dict) -> dict:
    return process_job(job)


if __name__ == "__main__":
    print("[handler] Initializing RunPod serverless listener...", flush=True)
    runpod.serverless.start({"handler": handler})

