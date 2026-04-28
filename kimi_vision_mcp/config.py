"""Configuration — all from environment variables with sensible defaults."""

import os

# === Required ===
VISION_API_KEY = os.getenv("VISION_API_KEY", "")
# Note: VISION_API_KEY is checked lazily in vision.py when making API calls.
# This allows the server to start and register tools without the key set,
# which prevents MCP connection failures on startup.

# === Optional (with defaults) ===
VISION_API_URL = os.getenv(
    "VISION_API_URL", "https://zhiyunapi.org/v1/chat/completions"
)
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o-mini")

# === Image constraints ===
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
MAX_FILE_SIZE_MB = 20
MAX_RAW_SIZE_MB = 5
MAX_IMAGE_DATA_CHARS = 28_000_000  # ~20MB decoded

# === Image compression ===
VISION_MAX_PIXELS = 2048 * 2048
VISION_JPEG_QUALITY = 85

# === Agent orchestration ===
MAX_CONCURRENT_AGENTS = int(os.getenv("MAX_CONCURRENT_AGENTS", "3"))
EXHAUSTIVE_GRID_SIZE = int(os.getenv("EXHAUSTIVE_GRID_SIZE", "3"))  # 3x3 grid

# === Retry ===
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY_BASE = float(os.getenv("RETRY_DELAY_BASE", "2.0"))

# === HTTP ===
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "120.0"))
HTTP_CONNECT_TIMEOUT = float(os.getenv("HTTP_CONNECT_TIMEOUT", "10.0"))
