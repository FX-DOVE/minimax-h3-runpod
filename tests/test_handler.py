from __future__ import annotations

import httpx
import pytest
from botocore.exceptions import ClientError

import handler
from src.media import UnsafeMediaURL
from src.vllm_client import VLLMGenerationFailed


class Generator:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def generate(self, request, output_path, **kwargs):
        self.calls.append((request, output_path, kwargs))
        if self.error:
            raise self.error
        output_path.write_bytes(b"video")
        return output_path


class Storage:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def upload_video(self, path, job_id):
        self.calls.append((path, job_id))
        if self.error:
            raise self.error
        return "prefix/job.mp4", "https://signed.example/job.mp4"


def test_success_and_work_directory_cleanup(monkeypatch, settings):
    monkeypatch.setattr(handler, "settings", settings)
    generator, storage = Generator(), Storage()
    result = handler.process_job(
        {"id": "abc", "input": {"task": "t2va", "prompt": "ocean", "seed": 42}},
        generator=generator,
        object_storage=storage,
    )
    assert result == {
        "video_url": "https://signed.example/job.mp4",
        "object_key": "prefix/job.mp4",
        "task": "t2va",
        "model": "MiniMaxAI/MiniMax-H3",
        "duration_seconds": 8.7,
        "fps": 24,
        "native_audio": True,
        "aspect_ratio": "16:9",
        "seed": 42,
    }
    output_path = generator.calls[0][1]
    assert storage.calls[0][1] == "abc"
    assert not output_path.parent.exists()


def test_fl2va_downloads_frames_and_passes_them_in_order(monkeypatch, settings, tmp_path):
    monkeypatch.setattr(handler, "settings", settings)
    downloads = []
    def download(url, destination, _settings):
        downloads.append((url, destination.name))
        destination.write_bytes(b"image")
        return destination, "image/png"
    monkeypatch.setattr(handler, "download_image", download)
    generator = Generator()
    result = handler.process_job({"input": {
        "task": "fl2va", "prompt": "morph", "aspect_ratio": "auto",
        "first_frame_url": "https://x/first", "last_frame_url": "https://x/last",
    }}, generator=generator, object_storage=Storage())
    assert result["task"] == "fl2va"
    assert downloads == [("https://x/first", "first-frame"), ("https://x/last", "last-frame")]
    kwargs = generator.calls[0][2]
    assert kwargs["first_frame"][0].name == "first-frame"
    assert kwargs["last_frame"][0].name == "last-frame"
    assert not generator.calls[0][1].parent.exists()


@pytest.mark.parametrize("job", [{}, {"input": []}, {"input": {"task": "t2va", "prompt": ""}}])
def test_invalid_input_does_not_invoke_dependencies(job):
    generator, storage = Generator(), Storage()
    result = handler.process_job(job, generator=generator, object_storage=storage)
    assert result["error"] == "invalid_input"
    assert result["details"]
    assert not generator.calls and not storage.calls


@pytest.mark.parametrize(
    "error,expected",
    [
        (UnsafeMediaURL("private"), "invalid_media"),
        (ValueError("bad image"), "invalid_media"),
        (VLLMGenerationFailed("bad generation"), "generation_failed"),
        (httpx.ConnectError("offline"), "upstream_failed"),
        (RuntimeError("sensitive traceback detail"), "internal_error"),
    ],
)
def test_sanitized_error_mapping_and_cleanup(monkeypatch, settings, error, expected):
    monkeypatch.setattr(handler, "settings", settings)
    generator = Generator(error)
    result = handler.process_job(
        {"input": {"task": "t2va", "prompt": "x"}},
        generator=generator,
        object_storage=Storage(),
    )
    assert result["error"] == expected
    assert str(error) not in result.get("message", "")
    assert not generator.calls[0][1].parent.exists()


def test_storage_error_mapping_and_cleanup(monkeypatch, settings):
    monkeypatch.setattr(handler, "settings", settings)
    error = ClientError({"Error": {"Code": "500", "Message": "secret detail"}}, "PutObject")
    generator = Generator()
    result = handler.process_job(
        {"input": {"task": "t2va", "prompt": "x"}},
        generator=generator,
        object_storage=Storage(error),
    )
    assert result["error"] == "storage_failed"
    assert "secret detail" not in result["message"]
    assert not generator.calls[0][1].parent.exists()


class DummyProcess:
    def __init__(self, returncode=None):
        self.returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def test_ensure_vllm_running_dynamic_task_switch(monkeypatch, settings):
    monkeypatch.setattr(handler, "settings", settings)
    spawned_cmds = []

    def mock_popen(cmd, stdout=None, stderr=None):
        spawned_cmds.append(cmd)
        return DummyProcess()

    monkeypatch.setattr(handler.subprocess, "Popen", mock_popen)
    monkeypatch.setattr(handler.time, "sleep", lambda s: None)

    class MockResponse:
        status_code = 200

    monkeypatch.setattr(handler.httpx, "get", lambda url, timeout: MockResponse())

    # Start with T2VA
    handler._vllm_process = None
    handler._current_task = None
    res1 = handler.ensure_vllm_running("t2va")
    assert res1 is True
    assert handler._current_task == "t2va"
    assert "--task-type" in spawned_cmds[-1]
    assert "t2va" in spawned_cmds[-1]
    assert "T2VA" in spawned_cmds[-1][2]

    # Switch to FL2VA
    prev_proc = handler._vllm_process
    res2 = handler.ensure_vllm_running("fl2va")
    assert res2 is True
    assert handler._current_task == "fl2va"
    assert prev_proc.terminated is True
    assert "--task-type" in spawned_cmds[-1]
    assert "fl2va" in spawned_cmds[-1]
    assert "FL2VA" in spawned_cmds[-1][2]

    # Calling same task again should reuse running healthy instance without re-spawning
    cmd_count = len(spawned_cmds)
    res3 = handler.ensure_vllm_running("fl2va")
    assert res3 is True
    assert len(spawned_cmds) == cmd_count

