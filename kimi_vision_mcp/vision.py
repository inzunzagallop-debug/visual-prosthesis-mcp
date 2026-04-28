"""Vision API client + image processing pipeline."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
from pathlib import Path

import httpx
from PIL import Image

from kimi_vision_mcp.config import (
    HTTP_CONNECT_TIMEOUT,
    HTTP_TIMEOUT,
    MAX_FILE_SIZE_MB,
    MAX_IMAGE_DATA_CHARS,
    MAX_RAW_SIZE_MB,
    MAX_RETRIES,
    MIME_MAP,
    RETRY_DELAY_BASE,
    SUPPORTED_EXTENSIONS,
    VISION_API_KEY,
    VISION_API_URL,
    VISION_JPEG_QUALITY,
    VISION_MAX_PIXELS,
    VISION_MODEL,
)

logger = logging.getLogger("local-image")
JPEG_MIME = MIME_MAP[".jpeg"]

# === Shared HTTP client ===

_http_client: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(HTTP_TIMEOUT, connect=HTTP_CONNECT_TIMEOUT),
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
        )
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None


# === Image compression ===


def _downscale_and_compress(
    img: Image.Image, max_pixels: int, jpeg_quality: int
) -> tuple[bytes, str]:
    """Core compression: resize if needed, convert to RGB, save as JPEG."""
    width, height = img.size

    if width * height > max_pixels:
        ratio = (max_pixels / (width * height)) ** 0.5
        new_w = int(width * ratio)
        new_h = int(height * ratio)
        logger.info("Downscaling image %dx%d -> %dx%d", width, height, new_w, new_h)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    data = buf.getvalue()
    logger.info("Compressed image: %dx%d, %.1fKB", img.width, img.height, len(data) / 1024)
    return data, JPEG_MIME


def compress_image(
    file_path: str,
    max_pixels: int = VISION_MAX_PIXELS,
    jpeg_quality: int = VISION_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Downscale and compress an image file to JPEG. Returns (bytes, mime_type)."""
    try:
        img = Image.open(file_path)
        img.load()
    except Exception as exc:
        raise ValueError(f"Cannot open image file (corrupt or unsupported): {file_path}") from exc
    return _downscale_and_compress(img, max_pixels, jpeg_quality)


def compress_image_bytes(
    raw_bytes: bytes,
    max_pixels: int = VISION_MAX_PIXELS,
    jpeg_quality: int = VISION_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Compress already-decoded image bytes. Returns (bytes, mime_type)."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except Exception as exc:
        raise ValueError("Cannot decode image data (corrupt or unsupported format)") from exc
    return _downscale_and_compress(img, max_pixels, jpeg_quality)


# === Image loading ===


def _detect_mime_from_pil(img: Image.Image, fallback_ext: str | None = None) -> str:
    """Derive MIME type from a PIL image's detected format, falling back to extension."""
    fmt = img.format
    if fmt:
        key = f".{fmt.lower()}"
        if key in MIME_MAP:
            return MIME_MAP[key]
    if fallback_ext and fallback_ext in MIME_MAP:
        return MIME_MAP[fallback_ext]
    return MIME_MAP[".png"]


def load_image_as_base64(
    file_path: str,
    max_pixels: int = VISION_MAX_PIXELS,
    jpeg_quality: int = VISION_JPEG_QUALITY,
) -> tuple[str, str]:
    """Load an image file and return (base64_string, mime_type)."""
    path = Path(file_path)

    # Validate extension first (cheap)
    ext = path.suffix.lower()
    if ext not in MIME_MAP:
        raise ValueError(
            f"Unsupported file format: {ext}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Validate file size
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
    except OSError as exc:
        raise FileNotFoundError(f"Cannot access image file: {file_path}") from exc
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"Image too large: {size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB). "
            f"Please compress the image first."
        )

    # Open image (will fail naturally if corrupt/missing)
    try:
        img = Image.open(file_path)
        img.load()
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot open image (corrupt or unsupported): {file_path}") from exc

    width, height = img.size
    mime_type = _detect_mime_from_pil(img, ext)
    logger.info("Loaded image %s: %dx%d, %.1fMB", file_path, width, height, size_mb)

    if width * height <= max_pixels and size_mb < MAX_RAW_SIZE_MB:
        raw_bytes = path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("utf-8")
        return b64, mime_type

    compressed_bytes, compressed_mime = compress_image(file_path, max_pixels, jpeg_quality)
    b64 = base64.b64encode(compressed_bytes).decode("utf-8")
    return b64, compressed_mime


# === Image content building ===


def build_image_content(
    entry: dict,
    max_pixels: int = VISION_MAX_PIXELS,
    jpeg_quality: int = VISION_JPEG_QUALITY,
) -> dict:
    """Build a vision API content block from an image source entry."""
    if "image_url" in entry:
        return {"type": "image_url", "image_url": {"url": entry["image_url"]}}

    if "image_path" in entry:
        b64, mime = load_image_as_base64(entry["image_path"], max_pixels, jpeg_quality)

    elif "image_data" in entry:
        encoded = entry["image_data"]
        if len(encoded) > MAX_IMAGE_DATA_CHARS:
            raise ValueError(
                f"image_data too large: {len(encoded) / 1_000_000:.1f}MB encoded "
                f"(max ~{MAX_IMAGE_DATA_CHARS // 1_000_000}MB). Compress first."
            )

        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception:
            raise ValueError("Invalid base64 image data — check encoding.")

        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception as exc:
            raise ValueError("Cannot decode image_data (corrupt or unsupported format)") from exc

        width, height = img.size
        if width * height > max_pixels:
            compressed_bytes, _ = _downscale_and_compress(img, max_pixels, jpeg_quality)
            b64 = base64.b64encode(compressed_bytes).decode("utf-8")
            mime = JPEG_MIME
        else:
            mime = _detect_mime_from_pil(img)
            b64 = encoded
    else:
        raise ValueError(
            "Each image entry must contain one of: image_path, image_data, image_url"
        )

    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


# === Source resolution ===


def _collect_sources(
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
) -> dict[str, str]:
    """Collect non-None image sources into a dict."""
    provided: dict[str, str] = {}
    if image_path:
        provided["image_path"] = image_path
    if image_data:
        provided["image_data"] = image_data
    if image_url:
        provided["image_url"] = image_url
    return provided


def resolve_image_source(
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
) -> dict[str, str]:
    """Collect image sources; enforce exactly-one constraint."""
    provided = _collect_sources(image_path, image_data, image_url)
    if len(provided) != 1:
        names = list(provided.keys())
        raise ValueError(
            f"Provide exactly one image source. Got: {names if names else 'none'}. "
            f"Choose one of: image_path, image_data, image_url"
        )
    return provided


def resolve_image_source_multi(
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
) -> dict[str, str]:
    """Collect image sources; requires at least one."""
    provided = _collect_sources(image_path, image_data, image_url)
    if not provided:
        raise ValueError(
            "At least one image source required. "
            "Provide: image_path, image_data, or image_url"
        )
    return provided


# === Vision API calling ===


def _parse_http_status(msg: str) -> int:
    """Extract HTTP status code from an error message like 'Vision API HTTP 429: ...'."""
    m = re.search(r"HTTP (\d{3})", msg)
    return int(m.group(1)) if m else 0


def _is_transient_error(error_msg: str) -> bool:
    """Determine if an error is transient (worth retrying)."""
    status = _parse_http_status(error_msg)
    if status == 429:
        return True  # Rate limit
    if 500 <= status < 600:
        return True  # Server error
    lower = error_msg.lower()
    return "timeout" in lower or "connection" in lower


async def call_vision_api(
    content_parts: list[dict],
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
) -> str:
    """Make a single (non-retried) vision API call."""
    if not VISION_API_KEY:
        raise RuntimeError("VISION_API_KEY not configured.")

    model_name = model or VISION_MODEL

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_content = content_parts + [{"type": "text", "text": prompt}]
    messages.append({"role": "user", "content": user_content})

    payload = {"model": model_name, "messages": messages}

    client = _get_http_client()
    resp = await client.post(
        VISION_API_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {VISION_API_KEY}",
        },
        json=payload,
    )

    if resp.status_code != 200:
        raise RuntimeError(f"Vision API HTTP {resp.status_code}: {resp.text[:500]}")

    try:
        data = resp.json()
    except Exception:
        raise RuntimeError(f"Vision API returned non-JSON response: {resp.text[:500]}")

    if not isinstance(data, dict):
        raise RuntimeError(f"Vision API returned non-dict response: {type(data).__name__}")

    if "error" in data:
        err = data["error"]
        raise RuntimeError(
            f"Vision API error: {err.get('message', str(err))} "
            f"(type={err.get('type', 'unknown')})"
        )

    choices = data.get("choices")
    if not choices:
        raise RuntimeError(
            f"Vision API returned no choices. Object: {data.get('object', 'unknown')}"
        )

    message = choices[0].get("message")
    if not message:
        finish = choices[0].get("finish_reason", "unknown")
        raise RuntimeError(
            f"Vision API returned empty message (finish_reason={finish}). "
            f"Possibly content-filtered or token-limited."
        )

    content = message.get("content")
    if content is None:
        finish = choices[0].get("finish_reason", "unknown")
        raise RuntimeError(
            f"Vision API message missing content (finish_reason={finish}). "
            f"The model may have refused to answer or been filtered."
        )

    return content


async def call_vision_with_retry(
    content_parts: list[dict],
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
) -> str:
    """Call vision API with intelligent retry (transient errors only)."""
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await call_vision_api(content_parts, prompt, system_prompt, model)
        except RuntimeError as exc:
            last_error = exc
            if not _is_transient_error(str(exc)):
                raise
            logger.warning("Attempt %d/%d failed (transient): %s", attempt, MAX_RETRIES, exc)
        except Exception as exc:
            last_error = exc
            logger.warning("Attempt %d/%d failed (unexpected): %s", attempt, MAX_RETRIES, exc)

        if attempt < MAX_RETRIES:
            delay = RETRY_DELAY_BASE * (2 ** (attempt - 1))
            logger.info("Retrying in %.1fs...", delay)
            await asyncio.sleep(delay)

    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_error}") from last_error
