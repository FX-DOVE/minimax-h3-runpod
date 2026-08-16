from __future__ import annotations

from io import BytesIO
import ipaddress
from pathlib import Path
import socket

import httpx
from PIL import Image
import pytest

from src.media import (
    UnsafeMediaURL,
    _host_header,
    _pinned_request,
    _resolve_public_url,
    _validate_peer,
    _validate_public_url,
    download_image,
)


def png_bytes(size=(8, 6)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, "red").save(buffer, "PNG")
    return buffer.getvalue()


def public_dns(*ips):
    return [
        (
            socket.AF_INET6 if ipaddress.ip_address(ip).version == 6 else socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            (ip, 443),
        )
        for ip in ips
    ]


def test_rejects_non_http_credentials_invalid_port_and_private_dns(monkeypatch):
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("file:///etc/passwd")
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("https://user:pass@example.com/a.png")
    with pytest.raises(UnsafeMediaURL, match="port"):
        _validate_public_url("https://example.com:bad/a.png")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: public_dns("127.0.0.1"),
    )
    with pytest.raises(UnsafeMediaURL, match="public"):
        _validate_public_url("https://example.com/a.png")


def test_rejects_mixed_public_and_private_dns(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: public_dns("93.184.216.34", "10.0.0.1"),
    )
    with pytest.raises(UnsafeMediaURL):
        _validate_public_url("https://example.com/a.png")


def test_resolution_deduplicates_normalized_public_ips(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: public_dns("93.184.216.34", "93.184.216.34"),
    )
    url, addresses = _resolve_public_url("https://example.com/a.png")
    assert url == httpx.URL("https://example.com/a.png")
    assert addresses == ("93.184.216.34",)


def test_pinned_request_preserves_host_and_tls_sni():
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        request = _pinned_request(
            client,
            httpx.URL("https://images.example:8443/frame.png?x=1"),
            "93.184.216.34",
        )
    assert request.url == "https://93.184.216.34:8443/frame.png?x=1"
    assert request.headers["host"] == "images.example:8443"
    assert request.extensions["sni_hostname"] == "images.example"
    assert _host_header(httpx.URL("https://[2606:2800:220:1:248:1893:25c8:1946]/x")) == (
        "[2606:2800:220:1:248:1893:25c8:1946]"
    )


class PeerStream:
    def __init__(self, peer=None):
        self.peer = peer

    def get_extra_info(self, name):
        assert name == "server_addr"
        return self.peer


@pytest.mark.parametrize(
    "extensions,expected,match",
    [
        ({}, "93.184.216.34", "could not be verified"),
        ({"network_stream": PeerStream(None)}, "93.184.216.34", "could not be verified"),
        (
            {"network_stream": PeerStream(("93.184.216.35", 443))},
            "93.184.216.34",
            "did not match",
        ),
        (
            {"network_stream": PeerStream(("127.0.0.1", 443))},
            "127.0.0.1",
            "did not match",
        ),
    ],
)
def test_peer_validation_fails_closed(extensions, expected, match):
    with pytest.raises(UnsafeMediaURL, match=match):
        _validate_peer(httpx.Response(200, extensions=extensions), expected)


def test_peer_validation_accepts_matching_public_ip():
    response = httpx.Response(
        200,
        extensions={"network_stream": PeerStream(("93.184.216.34", 443))},
    )
    _validate_peer(response, "93.184.216.34")


def test_download_valid_image_with_bounded_injected_client(monkeypatch, settings, tmp_path: Path):
    monkeypatch.setattr("src.media._validate_public_url", lambda url: None)
    body = png_bytes()
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "image/png", "content-length": str(len(body))},
                content=body,
            )
        )
    )
    destination = tmp_path / "frame"
    assert download_image("https://images.example/frame", destination, settings, client) == (
        destination,
        "image/png",
    )
    assert destination.read_bytes() == body
    client.close()


def test_redirect_target_is_revalidated_and_private_target_rejected(monkeypatch, settings, tmp_path):
    visited = []

    def validate(url):
        visited.append(url)
        if "127.0.0.1" in url:
            raise UnsafeMediaURL("private")

    monkeypatch.setattr("src.media._validate_public_url", validate)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                302, headers={"location": "http://127.0.0.1/secret.png"}
            )
        )
    )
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
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers=headers, content=body)
        )
    )
    destination = tmp_path / "frame"
    with pytest.raises(ValueError):
        download_image("https://public.example/frame", destination, settings, client)
    assert not destination.exists()
    client.close()
