from __future__ import annotations

from io import BytesIO
from pathlib import Path
import socket

import httpx
from PIL import Image
import pytest

from src.media import UnsafeMediaURL, _validate_public_url, download_image


def png_bytes(size=(8, 6)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, "red").save(buffer, "PNG")
    return buffer.getvalue()


def test_rejects_non_http_credentials_and_private_dns(monkeypatch):
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("file:///etc/passwd")
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("https://user:pass@example.com/a.png")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(UnsafeMediaURL, match="public"):
        _validate_public_url("https://example.com/a.png")


def test_rejects_mixed_public_and_private_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443)),
    ])
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("https://example.com/a.png")


def test_download_valid_image(monkeypatch, settings, tmp_path: Path):
    monkeypatch.setattr("src.media._validate_public_url", lambda url: None)
    body = png_bytes()
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"content-type": "image/png", "content-length": str(len(body))}, content=body
    )))
    destination = tmp_path / "frame"
    assert download_image("https://images.example/frame", destination, settings, client) == (destination, "image/png")
    assert destination.read_bytes() == body
    client.close()


def test_redirect_target_is_revalidated_and_private_target_rejected(monkeypatch, settings, tmp_path):
    visited = []
    def validate(url):
        visited.append(url)
        if "127.0.0.1" in url:
            raise UnsafeMediaURL("private")
    monkeypatch.setattr("src.media._validate_public_url", validate)
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        302, headers={"location": "http://127.0.0.1/secret.png"}
    )))
    destination = tmp_path / "frame"
    with pytest.raises(UnsafeMediaURL):
        download_image("https://public.example/frame", destination, settings, client)
    assert visited == ["https://public.example/frame", "http://127.0.0.1/secret.png"]
    assert not destination.exists()
    client.close()


@pytest.mark.parametrize(
    "headers,body",
    [
        ({"content-type": "text/html"}, b"not an image"),
        ({"content-type": "image/png", "content-length": "1025"}, b""),
        ({"content-type": "image/jpeg"}, png_bytes()),
        ({"content-type": "image/png"}, b"broken"),
    ],
)
def test_invalid_or_oversized_media_is_removed(monkeypatch, settings, tmp_path, headers, body):
    monkeypatch.setattr("src.media._validate_public_url", lambda url: None)
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, headers=headers, content=body)))
    destination = tmp_path / "frame"
    with pytest.raises(ValueError):
        download_image("https://public.example/frame", destination, settings, client)
    assert not destination.exists()
    client.close()
