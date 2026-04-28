"""FastMCP server — tool registration for the visual-prosthesis MCP.

10 tools across 3 tiers:
  Tier 1 (quick perception):  quick_scan_image, read_image_text, analyze_image_detail
  Tier 2 (deep understanding): multi_agent_analyze, reason_over_image, compare_images, verify_visual_claim
  Tier 3 (sharp eye):          focus_region, exhaustive_describe
  Utility:                     list_vision_models
"""

from __future__ import annotations

import json
import logging
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from kimi_vision_mcp.agents import (
    CHAIN_STEP_PROMPTS,
    AGENT_PROFILES,
    build_scene_graph_prompt,
    memory_clear,
    memory_list_keys,
    memory_recall,
    memory_store,
    run_comparison,
    run_exhaustive_describe,
    run_focus_region,
    run_parallel_agents,
    run_reasoning_chain,
    run_single_agent,
    run_verification_chain,
    _hash_image_entry,
)
from kimi_vision_mcp.config import (
    EXHAUSTIVE_GRID_SIZE,
    MAX_CONCURRENT_AGENTS,
    VISION_API_URL,
    VISION_MODEL,
)
from kimi_vision_mcp.vision import (
    build_image_content,
    call_vision_with_retry,
    resolve_image_source,
    resolve_image_source_multi,
)

logger = logging.getLogger("local-image")

# Tool annotations — all tools are read-only
READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
)

mcp = FastMCP("local-image")


def _log_tool_entry(tool_name: str, details: str) -> None:
    logger.info("[%s] %s", tool_name, details)


# ===================================================================
# Tier 1: Quick Perception
# ===================================================================


@mcp.tool(
        annotations=READ_ONLY,
)
async def quick_scan_image(
    question: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Quickly scan an image for a brief overview.

    Best for: "what's this?", simple yes/no questions, quick thumbnails.

    Use this when you need a fast, concise answer — like glancing at something.
    For deep analysis, use analyze_image_detail or multi_agent_analyze instead.
    """
    _log_tool_entry(
        "quick_scan_image",
        f"question='{question[:80]}', source={_source_type(image_path, image_data, image_url)}",
    )
    entry = resolve_image_source(image_path, image_data, image_url)
    content = [build_image_content(entry)]
    prompt = f"{question}\n\nReply in 1 brief sentence. Be concise."
    return await call_vision_with_retry(content, prompt, system_prompt)


@mcp.tool(
        annotations=READ_ONLY,
)
async def read_image_text(
    question: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Extract and read text from an image.

    Best for: reading documents, code screenshots, signs, error messages.

    Preserves line breaks, spacing, and text hierarchy. Reports text positions.
    For just a quick glance at text, use quick_scan_image instead.
    """
    _log_tool_entry(
        "read_image_text",
        f"question='{question[:80]}', source={_source_type(image_path, image_data, image_url)}",
    )
    entry = resolve_image_source(image_path, image_data, image_url)
    content = [build_image_content(entry)]
    prompt = (
        f"{question}\n\nTranscribe all visible text exactly. "
        f"Preserve line breaks and spacing. For each text block, note its "
        f"approximate position (x%, y%) from top-left."
    )
    return await call_vision_with_retry(content, prompt, system_prompt)


@mcp.tool(
        annotations=READ_ONLY,
)
async def analyze_image_detail(
    question: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Thoroughly analyze an image with structured detail.

    Best for: UI/UX review, visual comparison, debugging, complex scenes.

    Returns analysis organized as: Summary, Layout, Text Content,
    Visual Details, and Key Observations. For multi-agent collaborative
    analysis with even more depth, use multi_agent_analyze.
    """
    _log_tool_entry(
        "analyze_image_detail",
        f"question='{question[:80]}', source={_source_type(image_path, image_data, image_url)}",
    )
    entry = resolve_image_source(image_path, image_data, image_url)
    content = [build_image_content(entry)]
    prompt = (
        f"{question}\n\nFormat your response as:\n"
        f"1) Summary — 2-3 sentence overview\n"
        f"2) Layout — spatial arrangement and component hierarchy\n"
        f"3) Text Content — all visible text with positions\n"
        f"4) Visual Details — colors, styles, notable elements\n"
        f"5) Key Observations — most important findings"
    )
    return await call_vision_with_retry(content, prompt, system_prompt)


# ===================================================================
# Tier 2: Deep Understanding
# ===================================================================


@mcp.tool(
        annotations=READ_ONLY,
)
async def multi_agent_analyze(
    question: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    roles: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Collaborative multi-agent visual analysis with specialized AI agents.

    Multiple AI agents — each with a different specialty — analyze the SAME image
    in parallel, then a synthesizer agent merges their findings into a comprehensive
    report. This is like having a panel of experts examine the image together.

    This tool demonstrates MULTI-AGENT COLLABORATION: object detector, text
    extractor, layout analyzer, color stylist, and semantic analyst work
    simultaneously, each contributing their unique perspective.

    Use for: complex images requiring multiple perspectives, or when a single
    analysis would miss important details.
    """
    role_list = _parse_roles(roles)
    _log_tool_entry(
        "multi_agent_analyze",
        f"roles={role_list}, question='{question[:60]}', "
        f"source={_source_type(image_path, image_data, image_url)}",
    )

    entry = resolve_image_source(image_path, image_data, image_url)
    img_hash = _hash_image_entry(entry)

    # Check visual memory for cached analysis
    cached = memory_recall(img_hash, "multi_agent")
    if cached:
        _log_tool_entry("multi_agent_analyze", "cache hit")
        return _format_multi_agent_result(cached)

    result = await run_parallel_agents(entry, question, role_list)

    # Store in visual memory
    memory_store(img_hash, "multi_agent", result)

    return _format_multi_agent_result(result)


@mcp.tool(
        annotations=READ_ONLY,
)
async def reason_over_image(
    question: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    chain_depth: int | None = 4,
    system_prompt: str | None = None,
) -> str:
    """Multi-step chain-of-thought visual reasoning over an image.

    The AI progresses through a reasoning chain — Observe → Identify →
    Interpret → Conclude — with each step receiving the full context of
    all prior steps. This is like thinking out loud while studying an image.

    This tool demonstrates LONG-CHAIN REASONING: each step builds on
    previous observations to reach deeper conclusions.

    Use for: complex questions requiring step-by-step analysis, debugging
    visual issues, or when the answer depends on connecting multiple observations.
    """
    depth = max(2, min(chain_depth or 4, 4))
    _log_tool_entry(
        "reason_over_image",
        f"depth={depth}, question='{question[:60]}', "
        f"source={_source_type(image_path, image_data, image_url)}",
    )

    entry = resolve_image_source(image_path, image_data, image_url)
    result = await run_reasoning_chain(entry, question, depth)

    return _format_chain_result(result)


@mcp.tool(
        annotations=READ_ONLY,
)
async def compare_images(
    question: str,
    image1_path: str | None = None,
    image1_data: str | None = None,
    image1_url: str | None = None,
    image2_path: str | None = None,
    image2_data: str | None = None,
    image2_url: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Compare two images using parallel analysis and collaborative synthesis.

    Both images are analyzed simultaneously by specialized agents, then a
    comparison agent identifies similarities, differences, and key insights.

    This tool demonstrates PARALLEL MULTI-AGENT COLLABORATION: two analysis
    pipelines run concurrently, then merge findings.

    Use for: before/after comparisons, UI diff, finding changes, A/B testing review.
    Provide EXACTLY ONE source per image (path, data, or URL).

    Example: compare_images(question="What changed?", image1_path="/before.png", image2_path="/after.png")
    """
    _log_tool_entry(
        "compare_images",
        f"question='{question[:60]}'",
    )

    entry1 = resolve_image_source(image1_path, image1_data, image1_url)
    entry2 = resolve_image_source(image2_path, image2_data, image2_url)

    result = await run_comparison(entry1, entry2, question)

    return _format_comparison_result(result)


@mcp.tool(
        annotations=READ_ONLY,
)
async def verify_visual_claim(
    claim: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Verify a claim against visual evidence using a critic agent.

    The AI first analyzes the image, then a dedicated critic agent cross-checks
    the claim against actual visual evidence. Returns a structured verdict with
    supporting evidence, counter-evidence, and a confidence score (1-5).

    This tool demonstrates SELF-VERIFICATION and LONG-CHAIN reasoning: the system
    checks its own work before giving you an answer.

    Use for: fact-checking visual claims, verifying UI states, confirming "is this
    really what I think it is?" questions.

    Example: verify_visual_claim(claim="The submit button is red", image_path="/form.png")
    """
    _log_tool_entry(
        "verify_visual_claim",
        f"claim='{claim[:80]}', source={_source_type(image_path, image_data, image_url)}",
    )

    entry = resolve_image_source(image_path, image_data, image_url)
    result = await run_verification_chain(entry, claim)

    return _format_verification_result(result)


# ===================================================================
# Tier 3: Sharp Eye — Specialized Vision Capabilities
# ===================================================================


@mcp.tool(
        annotations=READ_ONLY,
)
async def focus_region(
    region: str,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    question: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Focus intensely on a specific region of an image — like leaning in to inspect.

    The AI first locates the region you describe (semantically or by coordinates),
    then analyzes it at maximum detail. Much more precise than analyzing the
    whole image at once.

    This is like foveal vision — high-resolution analysis of just one spot.
    Combine with multi_agent_analyze for the big picture, then focus_region
    for the details that matter.

    Use for: reading small text, inspecting a specific UI element,
    checking details in a busy scene, zooming into a chart or diagram.

    Examples:
    - focus_region(region="top right corner", image_path="/screenshot.png")
    - focus_region(region="the error message in red", image_path="/error.png")
    - focus_region(region="x:70%, y:10%, w:25%, h:15%", image_path="/ui.png")
    """
    _log_tool_entry(
        "focus_region",
        f"region='{region[:60]}', source={_source_type(image_path, image_data, image_url)}",
    )

    entry = resolve_image_source(image_path, image_data, image_url)
    img_hash = _hash_image_entry(entry)

    # Check visual memory
    cached = memory_recall(img_hash, f"focus_{region}")
    if cached:
        _log_tool_entry("focus_region", "cache hit")
        return (
            f"## Focus Region: {region} (cached)\n\n"
            f"### Location & Initial Scan\n{cached['location_and_scan']}\n\n"
            f"### High-Resolution Detail\n{cached['detailed_view']}"
        )

    q = question or "Describe this specific region in extreme detail."
    result = await run_focus_region(entry, region, q)
    memory_store(img_hash, f"focus_{region}", result)

    return (
        f"## Focus Region: {region}\n\n"
        f"### Location & Initial Scan\n{result['location_and_scan']}\n\n"
        f"### High-Resolution Detail\n{result['detailed_view']}"
    )


@mcp.tool(
        annotations=READ_ONLY,
)
async def exhaustive_describe(
    question: str | None = None,
    image_path: str | None = None,
    image_data: str | None = None,
    image_url: str | None = None,
    grid_size: int | None = 3,
    system_prompt: str | None = None,
) -> str:
    """Exhaustively describe an entire image using multi-scale progressive scanning.

    This is the most powerful tool for seeing an image. It uses a THREE-LEVEL scan:
    1. PANORAMA — broad overview of the entire image
    2. ZONE SCAN — the image is divided into a grid, and EACH zone is analyzed
       in detail independently (like scanning with a magnifying glass)
    3. SYNTHESIS — all findings are merged into one comprehensive description

    Between 3-17 vision API calls depending on grid_size. This produces the
    richest, most detailed understanding possible — like "painting" the image
    as text so a blind LLM can truly "see" it.

    Use for: critical images where no detail can be missed, complex diagrams,
    dense UIs, or when you need to answer precise spatial questions later
    without re-analyzing.

    The result is stored in visual memory — subsequent focus_region calls on
    the same image will be instant.
    """
    gs = max(2, min(grid_size or 3, 4))
    _log_tool_entry(
        "exhaustive_describe",
        f"grid={gs}x{gs}, source={_source_type(image_path, image_data, image_url)}",
    )

    entry = resolve_image_source(image_path, image_data, image_url)
    img_hash = _hash_image_entry(entry)

    # Check visual memory
    cached = memory_recall(img_hash, "exhaustive")
    if cached:
        _log_tool_entry("exhaustive_describe", "cache hit — returning stored result")
        return cached["exhaustive_description"]

    q = question or "Describe everything visible in this image exhaustively."
    result = await run_exhaustive_describe(entry, q, grid_size=gs)

    # Store in visual memory
    memory_store(img_hash, "exhaustive", result)
    memory_store(img_hash, "panorama", result["panorama"])

    return result["exhaustive_description"]


# ===================================================================
# Utility
# ===================================================================


@mcp.tool(
        annotations=READ_ONLY,
)
async def list_vision_models() -> str:
    """List available vision models and the current configuration.

    Returns the currently configured model and API endpoint.
    """
    return (
        f"Current configuration:\n"
        f"- Model: {VISION_MODEL}\n"
        f"- API: {VISION_API_URL}\n"
        f"- Agent concurrency: {MAX_CONCURRENT_AGENTS}\n"
        f"- Exhaustive scan default grid: {EXHAUSTIVE_GRID_SIZE}x{EXHAUSTIVE_GRID_SIZE}\n"
        f"\nAvailable agent roles ({len(AGENT_PROFILES)}):\n"
        f"- " + "\n- ".join(AGENT_PROFILES.keys()) + "\n"
        f"\nReasoning chain steps ({len(CHAIN_STEP_PROMPTS)}):\n"
        f"- " + "\n- ".join(label for label, _ in CHAIN_STEP_PROMPTS)
    )


# ===================================================================
# Helpers
# ===================================================================


def _source_type(
    image_path: str | None,
    image_data: str | None,
    image_url: str | None,
) -> str:
    if image_path:
        return f"file:{image_path[-60:]}"
    if image_data:
        return f"b64:{len(image_data)}chars"
    if image_url:
        return f"url:{image_url[-60:]}"
    return "none"


def _parse_roles(roles: str | None) -> list[str]:
    available = {
        "object_detector",
        "text_extractor",
        "layout_analyzer",
        "color_stylist",
        "semantic_analyzer",
    }
    if not roles:
        return sorted(available)
    parsed = [r.strip() for r in roles.split(",") if r.strip() in available]
    return parsed or sorted(available)


def _format_multi_agent_result(result: dict) -> str:
    lines = [
        f"## Multi-Agent Analysis ({len(result['roles_used'])} agents: {', '.join(result['roles_used'])})\n",
    ]
    for role in result["roles_used"]:
        if role in result.get("agents", {}):
            lines.append(f"### {role}\n{result['agents'][role]}\n")
    lines.append(f"### Synthesized Analysis\n{result['synthesis']}")
    return "\n".join(lines)


def _format_chain_result(result: dict) -> str:
    lines = [
        f"## Chain-of-Thought Reasoning ({result['steps_completed']} steps)\n",
    ]
    for step in result["chain"]:
        lines.append(f"### Step: {step['step']}\n{step['output']}\n")
    return "\n".join(lines)


def _format_comparison_result(result: dict) -> str:
    return (
        f"## Image Comparison\n\n"
        f"### Image A Analysis\n{result['image_a_analysis']}\n\n"
        f"### Image B Analysis\n{result['image_b_analysis']}\n\n"
        f"### Comparison\n{result['comparison']}"
    )


def _format_verification_result(result: dict) -> str:
    return (
        f"## Claim Verification\n\n"
        f"**Claim:** {result['claim']}\n\n"
        f"### Initial Analysis\n{result['initial_analysis']}\n\n"
        f"### Verification\n{result['verification']}"
    )


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    mcp.run(transport="stdio")
