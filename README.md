# Visual Prosthesis MCP

A visual-prosthesis MCP server that gives text-only LLMs near-vision-model understanding of images. Built with [FastMCP](https://github.com/jlowin/fastmcp).

Text-only LLMs have no eyes. This MCP acts as a **visual prosthesis** — using ultra-detailed, structured text descriptions to replace visual signals, enabling LLMs to reason about images as if they had vision capabilities.

## Features

### Quick Perception
| Tool | Description |
|------|-------------|
| `quick_scan_image` | Fast 1-sentence overview |
| `read_image_text` | OCR: extract all text with positions |
| `analyze_image_detail` | Single-pass structured analysis |

### Deep Understanding (multi-agent + long-chain reasoning)
| Tool | Description | Demonstrates |
|------|-------------|-------------|
| `multi_agent_analyze` | Parallel specialized agents → synthesis | Multi-agent collaboration |
| `reason_over_image` | Observe → Identify → Interpret → Conclude | Long-chain reasoning |
| `compare_images` | Two images analyzed in parallel → diff | Parallel + collaborative |
| `verify_visual_claim` | Claim → analysis → critic → verdict | Self-verification |

### Sharp Eye (specialized vision)
| Tool | Description |
|------|-------------|
| `focus_region` | Zoom into a specific region with max detail |
| `exhaustive_describe` | Multi-scale scan: panorama → 3x3 grid → synthesis (3-17 API calls) |

### Utility
| Tool | Description |
|------|-------------|
| `list_vision_models` | Show current config and available agent roles |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export VISION_API_KEY="your-api-key"          # Required
export VISION_API_URL="https://zhiyunapi.org/v1/chat/completions"  # Optional, this is the default
export VISION_MODEL="gpt-4o-mini"                                     # Optional, this is the default
```

### 3. Run the server

```bash
python -m kimi_vision_mcp.server
```

The server uses **stdio transport** for MCP integration with Claude Code.

### 4. Configure in Claude Code

Add to your MCP settings:

```json
{
  "mcpServers": {
    "local-image": {
      "command": "python",
      "args": ["-m", "kimi_vision_mcp.server"],
      "cwd": "/path/to/visual-prosthesis-mcp",
      "env": {
        "VISION_API_KEY": "your-api-key"
      }
    }
  }
}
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

### Data Pipeline

Every tool call follows this flow:

```
Tool receives (image_path | image_data | image_url)
  → resolve_image_source() — enforce exactly-one constraint
  → build_image_content() — load/compress/base64 → vision content block
  → call_vision_with_retry() — HTTP POST with smart retry (5xx, 429, timeouts)
  → return text result to MCP client
```

## Agent Roles

Used by `multi_agent_analyze` and internally by orchestration engines:

| Role | Specialty |
|------|-----------|
| `object_detector` | Objects, bounding boxes, spatial relationships |
| `text_extractor` | OCR, text positions, font styles |
| `layout_analyzer` | UI structure, component hierarchy, grid systems |
| `color_stylist` | Hex codes, palettes, contrast ratios, visual effects |
| `semantic_analyzer` | Scene type, intent, emotion, cultural references |
| `critic` | Fact-checking, evidence verification, confidence scoring |
| `synthesizer` | Merge multiple analyses, resolve contradictions |

## Key Design Patterns

### Multi-Scale Progressive Scan (`exhaustive_describe`)

```
Panorama (whole image overview)
  → Grid partition (3x3 by default)
  → Per-zone deep scan (9 parallel API calls, semaphore-gated)
  → Cross-zone synthesis (merge + deduplicate)
  → Structured output (objects, text, layout, colors, meaning)
```

### Visual Memory

Analysis results are cached in-process by image hash (LRU, max 64 entries). `exhaustive_describe` stores panorama + zone results; subsequent `focus_region` on the same image gets an instant cache hit.

### Smart Retry

- Retries only transient errors (5xx, 429 rate limits, timeouts)
- Exponential backoff: 2s → 4s → 8s
- Non-retryable errors (4xx, auth failures) fail immediately

## Supported Image Formats

PNG, JPG, JPEG, WEBP, GIF. Max file size 20MB. Images > 2048x2048 or > 5MB are auto-compressed.

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## License

[MIT](LICENSE)
