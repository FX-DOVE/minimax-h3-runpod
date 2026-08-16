from __future__ import annotations

import ipaddress
from pathlib import Path
import socket
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image, UnidentifiedImageError

from .config import Settings


class UnsafeMediaURL(ValueError):
    pass


_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_IMAGE_ACCEPT = "image/jpeg,image/png,image/webp"


def _resolve_public_url(url: str) -> tuple[httpx.URL, tuple[str, ...]]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeMediaURL("Image URL must use http or https")
    if parsed.username or parsed.password:
        raise UnsafeMediaURL("Image URL must not contain credentials")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeMediaURL("Image URL has an invalid port") from exc
    try:
        addresses = socket.getaddrinfo(
            parsed.hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except (socket.gaierror, UnicodeError) as exc:
        raise UnsafeMediaURL("Image URL hostname could not be resolved") from exc
    if not addresses:
        raise UnsafeMediaURL("Image URL hostname could not be resolved")

    public_ips: list[str] = []
    for entry in addresses:
        try:
            address = ipaddress.ip_address(entry[4][0].split("%", 1)[0])
        except ValueError as exc:
            raise UnsafeMediaURL("Image URL resolved to an invalid IP address") from exc
        if not address.is_global:
            raise UnsafeMediaURL("Image URL must resolve only to public IP addresses")
        normalized = address.compressed
        if normalized not in public_ips:
            public_ips.append(normalized)
    return httpx.URL(url), tuple(public_ips)


def _validate_public_url(url: str) -> None:
    """Validate URL syntax and require every current DNS result to be public."""
    _resolve_public_url(url)


def _validate_peer(response: httpx.Response, expected_ip: str) -> None:
    stream = response.extensions.get("network_stream")
    if stream is None:
        raise UnsafeMediaURL("Image connection peer could not be verified")
    try:
        peer = stream.get_extra_info("server_addr")
    except (AttributeError, OSError) as exc:
        raise UnsafeMediaURL("Image connection peer could not be verified") from exc
    if not peer:
        raise UnsafeMediaURL("Image connection peer could not be verified")
    try:
        address = ipaddress.ip_address(str(peer[0]).split("%", 1)[0])
    except (ValueError, TypeError, IndexError) as exc:
        raise UnsafeMediaURL("Image connection peer could not be verified") from exc
    if not address.is_global or address != ipaddress.ip_address(expected_ip):
        raise UnsafeMediaURL("Image connection peer did not match the validated address")


def _host_header(url: httpx.URL) -> str:
    default_port = 443 if url.scheme == "https" else 80
    host = url.host
    if ":" in host:
        host = f"[{host}]"
    return host if url.port in {None, default_port} else f"{host}:{url.port}"


def _pinned_request(
    client: httpx.Client,
    url: httpx.URL,
    ip: str,
) -> httpx.Request:
    headers = {"Accept": _IMAGE_ACCEPT, "Host": _host_header(url)}
    extensions = {"sni_hostname": url.host} if url.scheme == "https" else None
    return client.build_request(
        "GET",
        url.copy_with(host=ip),
        headers=headers,
        extensions=extensions,
    )


def _validate_image(path: Path, max_pixels: int) -> str:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError("Image dimensions exceed the allowed limit")
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Image must be JPEG, PNG, or WebP")
            media_type = Image.MIME.get(image.format)
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Content is not a valid image") from exc
    if not media_type:
        raise ValueError("Image format is unsupported")
    return media_type


def _download_response(
    response: httpx.Response,
    destination: Path,
    settings: Settings,
) -> tuple[Path, str]:
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError("Image URL returned an unsupported content type")
    declared_size = response.headers.get("content-length")
    try:
        too_large = bool(declared_size) and int(declared_size) > settings.max_image_bytes
    except ValueError as exc:
        raise ValueError("Image response has an invalid content length") from exc
    if too_large:
        raise ValueError("Image exceeds the allowed size")

    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with destination.open("wb") as output:
        for chunk in response.iter_bytes(64 * 1024):
            total += len(chunk)
            if total > settings.max_image_bytes:
                raise ValueError("Image exceeds the allowed size")
            output.write(chunk)
    detected_type = _validate_image(destination, settings.max_image_pixels)
    if detected_type != content_type:
        raise ValueError("Image content does not match its declared type")
    return destination, detected_type


def _download_with_injected_client(
    url: str,
    destination: Path,
    settings: Settings,
    client: httpx.Client,
) -> tuple[Path, str]:
    """Bounded test seam; production always uses pinned, peer-checked requests."""
    current_url = url
    for _ in range(4):
        _validate_public_url(current_url)
        with client.stream("GET", current_url, headers={"Accept": _IMAGE_ACCEPT}) as response:
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("Image redirect is missing a location")
                current_url = urljoin(current_url, location)
                continue
            return _download_response(response, destination, settings)
    raise ValueError("Image URL exceeded the redirect limit")


def download_image(
    url: str,
    destination: Path,
    settings: Settings,
    client: httpx.Client | None = None,
) -> tuple[Path, str]:
    try:
        if client is not None:
            return _download_with_injected_client(url, destination, settings, client)

        current_url = url
        for _ in range(4):
            original_url, public_ips = _resolve_public_url(current_url)
            response_error: httpx.HTTPError | None = None
            redirect_url: str | None = None
            for ip in public_ips:
                try:
                    with httpx.Client(
                        transport=httpx.HTTPTransport(retries=0, trust_env=False),
                        timeout=httpx.Timeout(30.0, connect=10.0),
                        follow_redirects=False,
                        trust_env=False,
                    ) as pinned_client:
                        request = _pinned_request(pinned_client, original_url, ip)
                        response = pinned_client.send(request, stream=True)
                        try:
                            _validate_peer(response, ip)
                            if response.status_code in _REDIRECT_STATUSES:
                                location = response.headers.get("location")
                                if not location:
                                    raise ValueError("Image redirect is missing a location")
                                redirect_url = urljoin(current_url, location)
                                break
                            return _download_response(response, destination, settings)
                        finally:
                            response.close()
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    response_error = exc
                    continue
            if redirect_url is not None:
                current_url = redirect_url
                continue
            if response_error is not None:
                raise response_error
            raise UnsafeMediaURL("Image URL had no validated address to connect to")
        raise ValueError("Image URL exceeded the redirect limit")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
