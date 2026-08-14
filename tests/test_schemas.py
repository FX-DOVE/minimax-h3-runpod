from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import GenerationInput, GenerationResult


def test_t2va_defaults_and_result_contract():
    request = GenerationInput(task="t2va", prompt="A fox in falling snow")
    assert request.aspect_ratio == "16:9"
    assert request.duration_seconds == 8.7
    assert request.seed == 0

    result = GenerationResult(
        video_url="https://signed.example/video",
        object_key="videos/a.mp4",
        task=request.task,
        duration_seconds=request.duration_seconds,
        aspect_ratio=request.aspect_ratio,
        seed=request.seed,
    )
    assert result.model == "MiniMaxAI/MiniMax-H3"
    assert result.fps == 24
    assert result.native_audio is True


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"task": "t2va", "prompt": "x", "first_frame_url": "https://example.test/a.png"}, "does not accept"),
        ({"task": "t2va", "prompt": "x", "aspect_ratio": "auto"}, "explicit aspect_ratio"),
        ({"task": "fl2va", "prompt": "x", "aspect_ratio": "auto"}, "requires first_frame_url"),
        ({"task": "fl2va", "prompt": "x", "first_frame_url": "https://example.test/a.png"}, "must be auto"),
    ],
)
def test_cross_field_validation(payload, message):
    with pytest.raises(ValidationError, match=message):
        GenerationInput.model_validate(payload)


def test_fl2va_accepts_first_and_last_frames():
    request = GenerationInput(
        task="fl2va",
        prompt="Transition from dawn to night",
        aspect_ratio="auto",
        first_frame_url="https://example.test/first.png",
        last_frame_url="https://example.test/last.png",
    )
    assert request.first_frame_url and request.last_frame_url


@pytest.mark.parametrize(
    "field,value",
    [
        ("duration_seconds", 3.9),
        ("duration_seconds", 15.1),
        ("seed", -1),
        ("num_inference_steps", 101),
        ("flow_shift", 0),
        ("audio_flow_shift", 31),
    ],
)
def test_bounded_generation_parameters(field, value):
    with pytest.raises(ValidationError):
        GenerationInput.model_validate({"task": "t2va", "prompt": "x", field: value})


def test_unknown_fields_and_blank_prompt_are_rejected():
    with pytest.raises(ValidationError):
        GenerationInput.model_validate({"task": "t2va", "prompt": "   ", "unknown": True})
