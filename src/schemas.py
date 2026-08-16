from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


AspectRatio = Literal["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
Task = Literal["t2va", "fl2va"]

# H3 requires dimensions divisible by 32. Landscape ratios keep a 768-pixel
# short side; portrait ratios are their exact transposes.
T2VA_DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "21:9": (1792, 768),
    "16:9": (1344, 768),
    "4:3": (1024, 768),
    "1:1": (768, 768),
    "3:4": (768, 1024),
    "9:16": (768, 1344),
}


class GenerationInput(BaseModel):
    """Stable public request contract; model-server knobs are deliberately bounded."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task: Task
    prompt: str = Field(min_length=1, max_length=20_000)
    duration_seconds: float = Field(default=8.7, ge=4.0, le=15.0)
    aspect_ratio: AspectRatio = "16:9"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    first_frame_url: str | None = Field(default=None, max_length=2_048)
    last_frame_url: str | None = Field(default=None, max_length=2_048)
    num_inference_steps: int = Field(default=50, ge=4, le=100)
    flow_shift: float = Field(default=12.0, ge=0.1, le=30.0)
    audio_flow_shift: float = Field(default=3.0, ge=0.1, le=30.0)

    @model_validator(mode="after")
    def validate_task_inputs(self) -> "GenerationInput":
        has_frames = bool(self.first_frame_url or self.last_frame_url)
        if self.task == "t2va":
            if has_frames:
                raise ValueError("t2va does not accept frame URLs")
            if self.aspect_ratio == "auto":
                raise ValueError("t2va requires an explicit aspect_ratio")
        else:
            if not has_frames:
                raise ValueError("fl2va requires first_frame_url and/or last_frame_url")
            if self.aspect_ratio != "auto":
                raise ValueError("fl2va aspect_ratio must be auto; it is derived from the frame")
        return self


class GenerationResult(BaseModel):
    video_url: str
    object_key: str
    task: Task
    model: str = "MiniMaxAI/MiniMax-H3"
    duration_seconds: float
    fps: int = 24
    native_audio: bool = True
    aspect_ratio: AspectRatio
    seed: int
