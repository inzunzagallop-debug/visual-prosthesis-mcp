"""Tests for kimi_vision_mcp — vision pipeline, agent orchestration, tool registration."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image


# ===================================================================
# Helpers
# ===================================================================


def _make_test_image(width=100, height=100, mode="RGB", fmt="PNG") -> bytes:
    """Create a small synthetic image in the requested format."""
    img = Image.new(mode, (width, height), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_test_image_file(tmp_path: Path, width=100, height=100, fmt="png") -> Path:
    """Create a test image file on disk."""
    file_path = tmp_path / f"test_image.{fmt}"
    img = Image.new("RGB", (width, height), color=(0, 128, 255))
    img.save(file_path, format=fmt.upper() if fmt != "jpg" else "JPEG")
    return file_path


# ===================================================================
# vision.py tests
# ===================================================================


class TestResolveImageSource:
    def test_single_path(self):
        from kimi_vision_mcp.vision import resolve_image_source

        result = resolve_image_source(image_path="/tmp/test.png")
        assert result == {"image_path": "/tmp/test.png"}

    def test_single_data(self):
        from kimi_vision_mcp.vision import resolve_image_source

        result = resolve_image_source(image_data="aGVsbG8=")
        assert result == {"image_data": "aGVsbG8="}

    def test_single_url(self):
        from kimi_vision_mcp.vision import resolve_image_source

        result = resolve_image_source(image_url="https://example.com/img.png")
        assert result == {"image_url": "https://example.com/img.png"}

    def test_none_provided_raises(self):
        from kimi_vision_mcp.vision import resolve_image_source

        with pytest.raises(ValueError, match="exactly one"):
            resolve_image_source()

    def test_multiple_provided_raises(self):
        from kimi_vision_mcp.vision import resolve_image_source

        with pytest.raises(ValueError, match="exactly one"):
            resolve_image_source(image_path="/a.png", image_url="http://b.png")


class TestCompressImage:
    def test_small_image_no_downscale(self, tmp_path):
        from kimi_vision_mcp.vision import compress_image

        path = _make_test_image_file(tmp_path, 100, 100, "png")
        data, mime = compress_image(str(path), max_pixels=2048 * 2048, jpeg_quality=85)
        assert mime == "image/jpeg"
        assert len(data) > 0

    def test_large_image_downscales(self, tmp_path):
        from kimi_vision_mcp.vision import compress_image

        path = _make_test_image_file(tmp_path, 3000, 2000, "png")
        max_px = 500 * 500
        data, mime = compress_image(str(path), max_pixels=max_px, jpeg_quality=85)
        assert mime == "image/jpeg"
        # Verify downscaled
        img = Image.open(io.BytesIO(data))
        assert img.width * img.height <= max_px

    def test_rgba_converts_to_rgb(self, tmp_path):
        from kimi_vision_mcp.vision import compress_image

        path = _make_test_image_file(tmp_path, 100, 100, "png")
        # Overwrite with RGBA image
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        img.save(path)
        data, mime = compress_image(str(path), max_pixels=2048 * 2048, jpeg_quality=85)
        assert mime == "image/jpeg"
        result = Image.open(io.BytesIO(data))
        assert result.mode == "RGB"


class TestLoadImageAsBase64:
    def test_valid_file(self, tmp_path):
        from kimi_vision_mcp.vision import load_image_as_base64

        path = _make_test_image_file(tmp_path, 50, 50, "png")
        b64, mime = load_image_as_base64(str(path))
        assert mime in ("image/png", "image/jpeg")  # P or JPEG if compressed
        assert len(b64) > 0
        # Verify decodes
        base64.b64decode(b64, validate=True)

    def test_missing_file(self):
        from kimi_vision_mcp.vision import load_image_as_base64

        with pytest.raises(FileNotFoundError):
            load_image_as_base64("/nonexistent/image.png")

    def test_unsupported_extension(self, tmp_path):
        from kimi_vision_mcp.vision import load_image_as_base64

        path = tmp_path / "test.txt"
        path.write_text("not an image")
        with pytest.raises(ValueError, match="Unsupported"):
            load_image_as_base64(str(path))


class TestBuildImageContent:
    def test_image_url_passthrough(self):
        from kimi_vision_mcp.vision import build_image_content

        result = build_image_content({"image_url": "https://example.com/a.png"})
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == "https://example.com/a.png"

    def test_invalid_entry_raises(self):
        from kimi_vision_mcp.vision import build_image_content

        with pytest.raises(ValueError, match="must contain"):
            build_image_content({"other_key": "value"})

    def test_overly_large_image_data_rejected(self):
        from kimi_vision_mcp.vision import build_image_content

        huge = "A" * 30_000_000  # >28MB encoded
        with pytest.raises(ValueError, match="too large"):
            build_image_content({"image_data": huge})

    def test_invalid_base64_rejected(self):
        from kimi_vision_mcp.vision import build_image_content

        with pytest.raises(ValueError, match="Invalid base64"):
            build_image_content({"image_data": "!!!not-valid-base64!!!"})


class TestRetryLogic:
    def test_is_transient_5xx(self):
        from kimi_vision_mcp.vision import _is_transient_error
        assert _is_transient_error("Vision API HTTP 500: Internal Server Error") is True
        assert _is_transient_error("Vision API HTTP 503: Service Unavailable") is True

    def test_is_transient_429(self):
        from kimi_vision_mcp.vision import _is_transient_error
        assert _is_transient_error("Vision API HTTP 429: Rate limit exceeded") is True

    def test_not_transient_4xx(self):
        from kimi_vision_mcp.vision import _is_transient_error
        assert _is_transient_error("Vision API HTTP 400: Bad Request") is False
        assert _is_transient_error("Vision API HTTP 401: Unauthorized") is False
        assert _is_transient_error("Vision API HTTP 404: Not Found") is False


# ===================================================================
# config.py tests
# ===================================================================


class TestConfig:
    def test_missing_api_key_does_not_crash_on_import(self, monkeypatch):
        """Config loads even without VISION_API_KEY — the key is checked
        lazily in vision.py when making actual API calls, so the MCP server
        can start and register tools without the env var set."""
        monkeypatch.delenv("VISION_API_KEY", raising=False)
        import importlib
        import kimi_vision_mcp.config
        importlib.reload(kimi_vision_mcp.config)
        from kimi_vision_mcp import config
        assert config.VISION_API_KEY == ""

    def test_defaults_load(self, monkeypatch):
        monkeypatch.setenv("VISION_API_KEY", "test-key")
        import importlib
        import kimi_vision_mcp.config
        importlib.reload(kimi_vision_mcp.config)
        from kimi_vision_mcp import config
        assert config.VISION_MODEL == "gpt-4o-mini"
        assert config.MAX_RETRIES == 3
        assert config.SUPPORTED_EXTENSIONS == {".png", ".jpg", ".jpeg", ".webp", ".gif"}


# ===================================================================
# agents.py tests
# ===================================================================


class TestAgentProfiles:
    def test_all_profiles_defined(self):
        from kimi_vision_mcp.agents import AGENT_PROFILES

        expected = {
            "object_detector",
            "text_extractor",
            "layout_analyzer",
            "color_stylist",
            "semantic_analyzer",
            "critic",
            "synthesizer",
        }
        assert set(AGENT_PROFILES.keys()) == expected

    def test_chain_prompts_defined(self):
        from kimi_vision_mcp.agents import CHAIN_STEP_PROMPTS

        assert len(CHAIN_STEP_PROMPTS) == 4
        labels = [label for label, _ in CHAIN_STEP_PROMPTS]
        assert labels == ["Observe", "Identify", "Interpret", "Conclude"]


class TestVisualMemory:
    def test_store_and_recall(self):
        from kimi_vision_mcp.agents import memory_store, memory_recall, memory_clear

        memory_clear("test_hash")
        memory_store("test_hash", "key1", {"data": 42})
        result = memory_recall("test_hash", "key1")
        assert result == {"data": 42}

    def test_missing_key_returns_none(self):
        from kimi_vision_mcp.agents import memory_recall

        assert memory_recall("nonexistent") is None
        assert memory_recall("nonexistent", "key") is None

    def test_list_keys(self):
        from kimi_vision_mcp.agents import memory_store, memory_list_keys, memory_clear

        memory_clear("test_list")
        memory_store("test_list", "a", 1)
        memory_store("test_list", "b", 2)
        keys = memory_list_keys("test_list")
        assert set(keys) == {"a", "b"}


class TestImageHash:
    def test_same_entry_same_hash(self):
        from kimi_vision_mcp.agents import _hash_image_entry

        h1 = _hash_image_entry({"image_path": "/tmp/a.png"})
        h2 = _hash_image_entry({"image_path": "/tmp/a.png"})
        assert h1 == h2

    def test_different_entry_different_hash(self):
        from kimi_vision_mcp.agents import _hash_image_entry

        h1 = _hash_image_entry({"image_path": "/tmp/a.png"})
        h2 = _hash_image_entry({"image_path": "/tmp/b.png"})
        assert h1 != h2


# ===================================================================
# server.py tests
# ===================================================================


class TestToolRegistration:
    def test_all_10_tools_registered(self):
        from kimi_vision_mcp.server import mcp

        tool_names = [t.name for t in mcp._tool_manager._tools.values()]
        expected = {
            "quick_scan_image",
            "read_image_text",
            "analyze_image_detail",
            "multi_agent_analyze",
            "reason_over_image",
            "compare_images",
            "verify_visual_claim",
            "focus_region",
            "exhaustive_describe",
            "list_vision_models",
        }
        assert set(tool_names) == expected

    def test_all_tools_have_readonly_annotation(self):
        from kimi_vision_mcp.server import mcp

        for tool in mcp._tool_manager._tools.values():
            assert tool.annotations is not None, f"{tool.name} missing annotations"
            assert tool.annotations.readOnlyHint is True, f"{tool.name} not readOnly"


class TestSourceTypeHelper:
    def test_path_shortened(self):
        from kimi_vision_mcp.server import _source_type

        result = _source_type("/very/long/path/to/image.png", None, None)
        assert "file:" in result
        assert "image.png" in result

    def test_data_shows_length(self):
        from kimi_vision_mcp.server import _source_type

        result = _source_type(None, "YWJjZGVm", None)
        assert "b64:" in result
        assert "8chars" in result


class TestParseRoles:
    def test_none_returns_all(self):
        from kimi_vision_mcp.server import _parse_roles

        roles = _parse_roles(None)
        assert len(roles) == 5
        assert "object_detector" in roles

    def test_specific_roles(self):
        from kimi_vision_mcp.server import _parse_roles

        roles = _parse_roles("object_detector,text_extractor")
        assert roles == ["object_detector", "text_extractor"]

    def test_invalid_roles_filtered(self):
        from kimi_vision_mcp.server import _parse_roles

        roles = _parse_roles("invalid_role, object_detector")
        assert roles == ["object_detector"]
