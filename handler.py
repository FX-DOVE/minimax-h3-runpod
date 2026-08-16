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
_vllm_process: subprocess.Popen | None = None
_current_task: str | None = None


def ensure_vllm_running(task: str = "fl2va") -> bool:
    global _vllm_process, _current_task
    task_normalized = task.lower().strip()
    health_url = f"{settings.vllm_base_url}/health"

    # If already running with the requested task and healthy, continue serving
    if _current_task == task_normalized and _vllm_process is not None and _vllm_process.poll() is None:
        try:
            r = httpx.get(health_url, timeout=3.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass

    # If another task is running or process is dead, terminate it
    if _vllm_process is not None:
        print(f"[handler] Switching task from '{_current_task}' to '{task_normalized}' (or restarting unhealthy vLLM)...", flush=True)
        try:
            _vllm_process.terminate()
            _vllm_process.wait(timeout=15)
        except Exception:
            try:
                _vllm_process.kill()
                _vllm_process.wait(timeout=5)
            except Exception:
                pass
        _vllm_process = None
        _current_task = None
        time.sleep(2)

    task_dir_name = "T2VA" if task_normalized == "t2va" else "FL2VA"
    model_root = os.getenv("MODEL_ROOT", "/runpod-volume/models/MiniMax-H3")
    model_dir = os.path.join(model_root, task_dir_name)

    print(f"[handler] Preparing model and launching vLLM-Omni for task '{task_normalized}' ({model_dir})...", flush=True)
    prep_script = Path("/app/scripts/prepare_models.sh")
    if prep_script.is_file():
        print(f"[handler] Running prepare_models.sh for {model_dir}...", flush=True)
        subprocess.run(["bash", str(prep_script), model_dir], check=True)

    vllm_host = os.getenv("VLLM_HOST", "127.0.0.1")
    vllm_port = os.getenv("VLLM_PORT", "8091")
    diff_attn = os.getenv("DIFFUSION_ATTENTION_BACKEND", "FLASH_ATTN")

    cmd = [
        "vllm", "serve", model_dir,
        "--omni",
        "--host", vllm_host,
        "--port", vllm_port,
        "--trust-remote-code",
        "--task-type", task_normalized,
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
    print(f"[handler] Spawning vLLM ({task_normalized}): {' '.join(cmd)}", flush=True)
    log_path = Path("/tmp/vllm.log")
    vllm_log_file = open(log_path, "w", buffering=1, encoding="utf-8")
    _vllm_process = subprocess.Popen(
        cmd,
        stdout=vllm_log_file,
        stderr=subprocess.STDOUT
    )
    _current_task = task_normalized

    deadline = time.time() + float(os.getenv("VLLM_STARTUP_TIMEOUT", "1800"))
    while time.time() < deadline:
        try:
            r = httpx.get(health_url, timeout=3.0)
            if r.status_code == 200:
                print(f"[handler] vLLM ({task_normalized}) is now healthy and ready to serve requests!", flush=True)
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
            _current_task = None
            raise RuntimeError(f"vLLM exited with code {_vllm_process.returncode}:\n{log_tail}")
        time.sleep(3)
    _current_task = None
    raise TimeoutError(f"vLLM ({task_normalized}) failed to become ready within timeout")



def process_job(
    job: dict,
    *,
    generator=vllm,
    object_storage=storage,
    ensure_running: bool = True
) -> dict:
    try:
        request = GenerationInput.model_validate(job.get("input", {}))
    except (AttributeError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            details = exc.errors(include_url=False, include_input=False)
        else:
            details = [{"type": "model_type", "msg": "Input must be an object", "loc": []}]
        return {"error": "invalid_input", "details": details}

    job_id = str(job.get("id") or "job")
    print(f"[handler] Processing job {job_id} (task: {request.task})...", flush=True)

    if ensure_running and generator is vllm:
        try:
            ensure_vllm_running(request.task)
        except Exception as exc:
            print(f"[handler] Failed to ensure vLLM ({request.task}): {exc}", flush=True)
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
    except VLLMGenerationFailed as exc:
        print(f"[handler] VLLM generation failed: {exc}", flush=True)
        return {"error": "generation_failed", "message": "MiniMax H3 video generation failed"}
    except httpx.HTTPError:
        return {"error": "upstream_failed", "message": "A frame image request failed"}
    except (BotoCoreError, ClientError):
        return {"error": "storage_failed", "message": "The generated video could not be stored"}
    except Exception as exc:
        print(f"[handler] Unexpected error: {exc}", flush=True)
        return {"error": "internal_error", "message": "An unexpected internal error occurred"}
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


def handler(job: dict) -> dict:
    return process_job(job)


if __name__ == "__main__":
    print("[handler] Initializing RunPod serverless listener...", flush=True)
    runpod.serverless.start({"handler": handler})

