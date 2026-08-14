from __future__ import annotations

import json
from urllib.parse import parse_qs

import httpx
import pytest

from src.schemas import GenerationInput
from src.vllm_client import VLLMClient, VLLMGenerationFailed


class CapturingTransport:
    def __init__(self, response_body=b"video", status=200, content_type="video/mp4"):
        self.response_body = response_body
        self.status = status
        self.content_type = content_type
        self.request = None

    def __call__(self, request):
        self.request = request
        request.read()
        return httpx.Response(self.status, headers={"content-type": self.content_type}, content=self.response_body)


def multipart_text(request: httpx.Request) -> str:
    return request.content.decode("latin1")


def test_t2va_maps_fields_without_files(settings, tmp_path):
    transport = CapturingTransport()
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        output = VLLMClient(settings, client).generate(
            GenerationInput(task="t2va", prompt="waves", aspect_ratio="21:9", seed=7),
            tmp_path / "output.mp4",
        )
    body = multipart_text(transport.request)
    form = parse_qs(body)
    assert transport.request.url == "https://vllm.example.test/v1/videos/sync"
    assert form["prompt"] == ["waves"]
    assert form["aspect_ratio"] == ["21:9"]
    assert form["fps"] == ["24"]
    assert 'filename=' not in body
    assert json.loads(form["extra_params"][0]) == {
        "task": "t2va", "duration": 8.7, "audio_flow_shift": 3.0
    }
    assert output.read_bytes() == b"video"


@pytest.mark.parametrize(
    "first,last,field,indices",
    [
        (True, False, "input_reference", [0]),
        (False, True, "input_reference", [-1]),
        (True, True, "input_references", [0, -1]),
    ],
)
def test_fl2va_multipart_frame_mapping(settings, tmp_path, first, last, field, indices):
    first_path, last_path = tmp_path / "first.png", tmp_path / "last.webp"
    first_path.write_bytes(b"first")
    last_path.write_bytes(b"last")
    kwargs = {}
    if first:
        kwargs["first_frame"] = (first_path, "image/png")
    if last:
        kwargs["last_frame"] = (last_path, "image/webp")
    request = GenerationInput(
        task="fl2va", prompt="animate", aspect_ratio="auto",
        first_frame_url="https://x/first" if first else None,
        last_frame_url="https://x/last" if last else None,
    )
    transport = CapturingTransport()
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        VLLMClient(settings, client).generate(request, tmp_path / "out.mp4", **kwargs)
    body = multipart_text(transport.request)
    assert body.count(f'name="{field}"') == sum((first, last))
    assert 'name="aspect_ratio"' not in body
    assert f'"frame_indices":{json.dumps(indices, separators=(",", ":"))}' in body
    if first:
        assert 'filename="first.png"' in body and "image/png" in body
    if last:
        assert 'filename="last.webp"' in body and "image/webp" in body


@pytest.mark.parametrize("status,content_type", [(500, "text/plain"), (200, "application/json")])
def test_generation_failure_removes_partial_output(settings, tmp_path, status, content_type):
    output = tmp_path / "out.mp4"
    transport = CapturingTransport(status=status, content_type=content_type)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(VLLMGenerationFailed):
            VLLMClient(settings, client).generate(GenerationInput(task="t2va", prompt="x"), output)
    assert not output.exists()


def test_oversized_video_is_rejected_and_removed(settings, tmp_path):
    output = tmp_path / "out.mp4"
    transport = CapturingTransport(response_body=b"x" * (settings.max_video_bytes + 1))
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(VLLMGenerationFailed, match="allowed size"):
            VLLMClient(settings, client).generate(GenerationInput(task="t2va", prompt="x"), output)
    assert not output.exists()
