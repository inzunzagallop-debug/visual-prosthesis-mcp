# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**kimi_vision_mcp** — A visual-prosthesis MCP server that gives blind LLMs near-vision-model understanding of images. Built with FastMCP. Package architecture: 5 modules.

## Philosophy

Text-only LLMs have no eyes. This MCP acts as a **visual prosthesis** — using ultra-detailed, structured text descriptions to replace visual signals, enabling LLMs to reason about images as if they had vision capabilities.

## Commands

```bash
# Activate venv
.venv/Scripts/activate   # Windows

# Run server (stdio transport for Claude Code MCP integration)
python -m kimi_vision_mcp.server

# Run all tests
pytest tests/ -v

# Run a single test by name
pytest tests/test_kimi_vision_mcp.py -k "test_missing_file" -v

# Run a test class
pytest tests/test_kimi_vision_mcp.py::TestRetryLogic -v

# Syntax check (quick validation without imports)
python -c "import ast; ast.parse(open('kimi_vision_mcp/server.py','r',encoding='utf-8').read()); print('OK')"
```

## Environment Variables

```bash
export VISION_API_KEY="your-api-key"          # Required (checked lazily on first API call)
export VISION_API_URL="https://zhiyunapi.org/v1/chat/completions"  # default
export VISION_MODEL="gpt-4o-mini"                                     # default
export MAX_CONCURRENT_AGENTS=3                                        # default
export MAX_RETRIES=3                                                   # default
```

## Architecture

```
kimi_vision_mcp/
  __init__.py    — lazy-load entry point (get_mcp())
  config.py      — all configuration via os.getenv() with defaults
  vision.py      — image pipeline (load → compress → API call) + retry logic
  agents.py      — 7 agent roles + 5 orchestration engines + visual memory
  server.py      — FastMCP instance + 10 tool registrations
```

### Module Dependency Flow
```
config.py  ←  vision.py  ←  agents.py  ←  server.py
 (env)        (image I/O)    (orchestration)  (MCP tools)
```

### Data Pipeline (every tool call)
```
Tool receives (image_path | image_data | image_url)
  → resolve_image_source() — enforce exactly-one constraint
  → build_image_content() — load/compress/base64 → OpenAI vision content block
  → call_vision_with_retry() — HTTP POST to vision API with smart retry
  → return text result to MCP client
```

### Image Source Triple Pattern
All tools accept exactly one of three image sources:
- `image_path` — local file path (auto-compressed if >2048x2048 or >5MB)
- `image_data` — base64-encoded image data
- `image_url` — remote URL (passed through directly)

### Concurrency Model
- Multi-agent tools use `asyncio.Semaphore(MAX_CONCURRENT_AGENTS)` to cap parallel vision API calls
- Shared `httpx.AsyncClient` (connection-pooled) across all requests
- Image content blocks built ONCE and reused across agents in the same operation

## Tools (10 total)

### Tier 1 — Quick Perception
| Tool | What it does |
|------|-------------|
| `quick_scan_image` | Fast 1-sentence overview |
| `read_image_text` | OCR: extract all text with positions |
| `analyze_image_detail` | Single-pass structured analysis |

### Tier 2 — Deep Understanding (multi-agent + long-chain reasoning)
| Tool | What it does | Demonstrates |
|------|-------------|-------------|
| `multi_agent_analyze` | Parallel specialized agents → synthesis | Multi-agent collaboration |
| `reason_over_image` | Observe → Identify → Interpret → Conclude | Long-chain reasoning |
| `compare_images` | Two images analyzed in parallel → diff | Parallel + collaborative |
| `verify_visual_claim` | Claim → analysis → critic → verdict | Self-verification |

### Tier 3 — Sharp Eye (specialized vision capabilities)
| Tool | What it does |
|------|-------------|
| `focus_region` | Zoom into a specific region with max detail |
| `exhaustive_describe` | Multi-scale scan: panorama → 3x3 grid → synthesis (3-17 API calls) |

### Utility
| Tool | What it does |
|------|-------------|
| `list_vision_models` | Show current config and available agent roles |

## Agent Roles (7)

Used by `multi_agent_analyze` and internally by orchestration engines:

- `object_detector` — objects, bounding boxes, spatial relationships
- `text_extractor` — OCR, text positions, font styles
- `layout_analyzer` — UI structure, component hierarchy, grid systems
- `color_stylist` — hex codes, palettes, contrast ratios, visual effects
- `semantic_analyzer` — scene type, intent, emotion, cultural references
- `critic` — fact-checking, evidence verification, confidence scoring
- `synthesizer` — merge multiple analyses, resolve contradictions

## Key Design Patterns

### Multi-Scale Progressive Scan (`exhaustive_describe`)
```
Panorama (whole image overview)
  → Grid partition (3x3 by default)
  → Per-zone deep scan (9 parallel VA calls, Semaphore-gated)
  → Cross-zone synthesis (merge + deduplicate)
  → Structured output (objects, text, layout, colors, meaning)
```

### Visual Memory (LRU cache, in-process)
Analysis results are cached by image hash (SHA-256, truncated to 16 hex chars).
Max 64 entries with LRU eviction. Keyed by operation type (`multi_agent`, `exhaustive`, `focus_{region}`).
`exhaustive_describe` → stores panorama + zone results. Subsequent `focus_region` on same image → instant cache hit.

### Smart Retry
- Retries only transient errors (5xx, 429 rate limits, timeouts)
- Exponential backoff: 2s → 4s → 8s
- Non-retryable errors (4xx, auth failures) fail immediately

## Dependencies

`mcp`, `httpx`, `Pillow` — see `requirements.txt`.
Dev: `pytest`, `pytest-asyncio`, `pytest-httpx` — see `requirements-dev.txt`.

## Supported Image Formats

PNG, JPG, JPEG, WEBP, GIF. Max file size 20MB. Images > 2048x2048 or > 5MB auto-compressed.
