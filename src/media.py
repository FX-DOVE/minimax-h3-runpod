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


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeMediaURL("Image URL must use http or https")
    if parsed.username or parsed.password:
        raise UnsafeMediaURL("Image URL must not contain credentials")
    try:
        addresses = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise UnsafeMediaURL("Image URL hostname could not be resolved") from exc
    if not addresses:
        raise UnsafeMediaURL("Image URL hostname could not be resolved")
    for entry in addresses:
        address = ipaddress.ip_address(entry[4][0].split("%", 1)[0])
        if not address.is_global:
            raise UnsafeMediaURL("Image URL must resolve only to public IP addresses")


def _validate_peer(response: httpx.Response) -> None:
    stream = response.extensions.get("network_stream")
    if stream is None:
        return
    peer = stream.get_extra_info("server_addr")
    if peer:
        address = ipaddress.ip_address(peer[0].split("%", 1)[0])
        if not address.is_global:
            raise UnsafeMediaURL("Image URL connected to a non-public IP address")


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


def download_image(
    url: str,
    destination: Path,
    settings: Settings,
    client: httpx.Client | None = None,
) -> tuple[Path, str]:
    owns_client = client is None
    client = client or httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=False,
        trust_env=False,
    )
    current_url = url
    try:
        for _ in range(4):
            _validate_public_url(current_url)
            with client.stream(
                "GET",
                current_url,
                headers={"Accept": "image/jpeg,image/png,image/webp"},
            ) as response:
                _validate_peer(response)
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Image redirect is missing a location")
                    current_url = urljoin(current_url, location)
                    continue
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
        raise ValueError("Image URL exceeded the redirect limit")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        if owns_client:
            client.close()
