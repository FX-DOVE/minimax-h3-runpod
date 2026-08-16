from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path

import httpx

from .config import Settings
from .schemas import GenerationInput, T2VA_DIMENSIONS


class VLLMGenerationFailed(RuntimeError):
    pass


class VLLMClient:
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client

    def generate(
        self,
        request: GenerationInput,
        output_path: Path,
        first_frame: tuple[Path, str] | None = None,
        last_frame: tuple[Path, str] | None = None,
    ) -> Path:
        frame_indices: list[int] = []
        if first_frame:
            frame_indices.append(0)
        if last_frame:
            frame_indices.append(-1)

        extra_params: dict[str, object] = {
            "task": request.task,
            "duration": request.duration_seconds,
            "audio_flow_shift": request.audio_flow_shift,
        }
        if frame_indices:
            extra_params["frame_indices"] = frame_indices

        data = {
            "prompt": request.prompt,
            "fps": "24",
            "num_inference_steps": str(request.num_inference_steps),
            "flow_shift": str(request.flow_shift),
            "seed": str(request.seed),
            "extra_params": json.dumps(extra_params, separators=(",", ":")),
        }
        if request.task == "t2va":
            width, height = T2VA_DIMENSIONS[request.aspect_ratio]
            data["width"] = str(width)
            data["height"] = str(height)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        client = self._client or httpx.Client(
            timeout=httpx.Timeout(float(self.settings.vllm_timeout_seconds), connect=10.0),
            follow_redirects=False,
            trust_env=False,
        )
        owns_client = self._client is None
        try:
            with ExitStack() as stack:
                files: list[tuple[str, tuple[str, object, str]]] = []
                frames = [frame for frame in (first_frame, last_frame) if frame]
                field_name = "input_reference" if len(frames) == 1 else "input_references"
                for path, media_type in frames:
                    file_handle = stack.enter_context(path.open("rb"))
                    files.append((field_name, (path.name, file_handle, media_type)))

                with client.stream(
                    "POST",
                    f"{self.settings.vllm_base_url}/v1/videos/sync",
                    data=data,
                    files=files or None,
                ) as response:
                    if response.status_code >= 400:
                        raise VLLMGenerationFailed(
                            f"vLLM generation request failed with status {response.status_code}"
                        )
                    media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                    if media_type != "video/mp4":
                        raise VLLMGenerationFailed("vLLM returned an unexpected content type")
                    total = 0
                    with output_path.open("wb") as output:
                        for chunk in response.iter_bytes(1024 * 1024):
                            total += len(chunk)
                            if total > self.settings.max_video_bytes:
                                raise VLLMGenerationFailed("vLLM output exceeded the allowed size")
                            output.write(chunk)
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise VLLMGenerationFailed("vLLM returned an empty video")
            return output_path
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            output_path.unlink(missing_ok=True)
            raise VLLMGenerationFailed("vLLM generation service was unavailable") from exc
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
        finally:
            if owns_client:
                client.close()
