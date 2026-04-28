"""Agent roles, orchestration engines, and multi-scale analysis.

The architecture: specialized "agent" system prompts are composed into
orchestration patterns — parallel, chain, verification, comparison, and
multi-scale progressive scan — to maximize information extraction from images.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any

from kimi_vision_mcp.config import EXHAUSTIVE_GRID_SIZE, MAX_CONCURRENT_AGENTS
from kimi_vision_mcp.vision import (
    build_image_content,
    call_vision_with_retry,
)

logger = logging.getLogger("local-image")

# ===================================================================
# Agent profiles — specialized system prompts for different roles
# ===================================================================

AGENT_PROFILES: dict[str, str] = {
    "object_detector": (
        "You are a precise visual object detector. For every object in the image, report: "
        "1) name, 2) bounding box as percentages (x%, y%, width%, height%) where (0,0) is "
        "top-left and (100,100) is bottom-right, 3) size relative to image, 4) confidence "
        "(high/medium/low). List all objects, no matter how small. Note spatial relationships "
        "between objects (above, below, left-of, right-of, inside, overlapping)."
    ),
    "text_extractor": (
        "You are an OCR specialist. Extract ALL visible text from the image. For each text "
        "block, report: 1) the exact text content, 2) its position as (x%, y%) from top-left, "
        "3) approximate font style (serif/sans-serif/monospace, bold/regular, size relative "
        "to image), 4) color of the text. Preserve line breaks, spacing, and text hierarchy. "
        "Include even small or partially visible text. Note if any text is cut off."
    ),
    "layout_analyzer": (
        "You are a UI/layout analyst. Describe the spatial arrangement and component hierarchy: "
        "1) overall layout pattern (grid, single-column, sidebar+main, etc.), 2) major sections "
        "with their approximate regions (x%, y%, w%, h%), 3) visual hierarchy — what draws "
        "attention first/second/third, 4) alignment and grouping patterns, 5) whitespace "
        "distribution. Be precise about positions and proportions."
    ),
    "color_stylist": (
        "You are a color and visual-style analyst. Report: 1) dominant colors with approximate "
        "hex codes, 2) color palette — primary, secondary, accent, background, text colors, "
        "3) contrast ratios between text and backgrounds (estimate WCAG compliance), "
        "4) visual style (flat, material, skeuomorphic, minimal, etc.), 5) any gradients, "
        "shadows, or visual effects. Be specific about which elements each color applies to."
    ),
    "semantic_analyzer": (
        "You are a semantic understanding specialist. Interpret the image: 1) what type of "
        "scene/content is this (dashboard, photo, diagram, meme, document, UI, etc.), "
        "2) what is the likely purpose or intent, 3) what is the emotional tone or mood, "
        "4) are there any cultural references, symbols, or metaphors, 5) what context would "
        "a viewer need to fully understand this image. Think deeply about meaning, not just "
        "surface content."
    ),
    "critic": (
        "You are a rigorous visual fact-checker. Your job is to verify claims against visual "
        "evidence. For each claim: 1) state whether the visual evidence SUPPORTS, CONTRADICTS, "
        "or is INCONCLUSIVE about the claim, 2) cite specific visual evidence (positions, "
        "colors, text, objects) that supports your judgment, 3) note any ambiguity or "
        "alternative interpretations, 4) provide a confidence score (1-5). Be skeptical "
        "and precise. If you cannot verify something, say so clearly."
    ),
    "synthesizer": (
        "You are an analysis synthesizer. You will receive multiple independent analyses of "
        "the same image from different specialists. Your job: 1) merge overlapping findings "
        "(identify when two agents describe the same thing), 2) resolve contradictions "
        "(flag disagreements explicitly), 3) produce a unified, structured summary that "
        "captures all unique insights, 4) organize by theme (objects, text, layout, color, "
        "meaning). Do not lose detail — be comprehensive. Flag anything that appears "
        "inconsistent between the different analyses."
    ),
}

# Chain-of-thought step prompts for reason_over_image
CHAIN_STEP_PROMPTS: list[tuple[str, str]] = [
    (
        "Observe",
        "Step 1 — OBSERVE: Describe EVERYTHING you see in this image in exhaustive detail. "
        "Do not interpret or draw conclusions yet. Just catalog: objects, text, colors, "
        "positions, sizes, spatial arrangements. Be maximally detailed.",
    ),
    (
        "Identify",
        "Step 2 — IDENTIFY: Based on your observations, identify and classify all elements. "
        "What type of scene is this? What is each object? What kind of interface/document/"
        "photo? Name specific components, patterns, and categories.",
    ),
    (
        "Interpret",
        "Step 3 — INTERPRET: What is happening in this image? What is the purpose, message, "
        "or story? What relationships exist between elements? What can you infer about "
        "context, intent, and meaning? Connect observations to conclusions.",
    ),
    (
        "Conclude",
        "Step 4 — CONCLUDE: Synthesize everything into a final answer. Address the original "
        "question directly. State your reasoning clearly. Note any uncertainties or "
        "limitations in your analysis. Provide actionable insights.",
    ),
]


# ===================================================================
# Single-agent execution
# ===================================================================


async def run_single_agent(
    image_entry: dict,
    question: str,
    agent_role: str,
    system_prompt_extra: str | None = None,
    model: str | None = None,
    content: list[dict] | None = None,
) -> str:
    """Run a single specialized agent against an image.

    If *content* is provided (pre-built image content blocks), reuse it
    instead of rebuilding from *image_entry* — avoids repeated disk reads
    and base64 encoding when many agents share the same image.
    """
    profile = AGENT_PROFILES.get(agent_role, "")
    system = profile
    if system_prompt_extra:
        system = f"{system}\n\n{system_prompt_extra}"

    if content is None:
        content = [build_image_content(image_entry)]
    return await call_vision_with_retry(content, question, system_prompt=system, model=model)


# ===================================================================
# Multi-agent parallel orchestration
# ===================================================================


async def run_parallel_agents(
    image_entry: dict,
    question: str,
    roles: list[str],
    max_concurrent: int = MAX_CONCURRENT_AGENTS,
    model: str | None = None,
) -> dict[str, Any]:
    """Run multiple agents in parallel, then synthesize results.

    Returns a dict with individual agent outputs and the synthesized summary.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    # Build image content ONCE — reuse across all agents to avoid
    # repeated disk reads and base64 encoding (expensive for large images).
    shared_content = [build_image_content(image_entry)]

    async def _run_one(role: str) -> tuple[str, str]:
        async with semaphore:
            logger.info("Agent '%s' starting...", role)
            result = await run_single_agent(image_entry, question, role, model=model, content=shared_content)
            logger.info("Agent '%s' done (%d chars)", role, len(result))
            return role, result

    tasks = [_run_one(role) for role in roles]
    results: dict[str, str] = {}
    for coro in asyncio.as_completed(tasks):
        role, output = await coro
        results[role] = output

    # Synthesize
    if len(roles) > 1:
        synthesis_prompt = _build_synthesis_prompt(question, results)
        synthesis = await run_single_agent(
            image_entry, synthesis_prompt, "synthesizer", model=model, content=shared_content
        )
    else:
        synthesis = results[roles[0]]

    return {
        "agents": results,
        "synthesis": synthesis,
        "roles_used": roles,
    }


def _build_synthesis_prompt(question: str, agent_results: dict[str, str]) -> str:
    """Build the synthesizer prompt from individual agent outputs."""
    parts = [
        f"Original question: {question}\n",
        "Below are independent analyses from different specialists. Synthesize them.\n",
    ]
    for role, output in agent_results.items():
        parts.append(f"=== {role} ===\n{output}\n")
    parts.append(
        "Produce a unified, structured analysis. Merge overlapping findings, "
        "flag contradictions, and organize by: Objects & Layout, Text Content, "
        "Colors & Style, Semantic Meaning, and Key Insights."
    )
    return "\n".join(parts)


# ===================================================================
# Chain reasoning engine
# ===================================================================


async def run_reasoning_chain(
    image_entry: dict,
    question: str,
    chain_depth: int = 4,
    model: str | None = None,
) -> dict[str, Any]:
    """Execute a chain-of-thought reasoning sequence over the image.

    Each step receives the outputs of all prior steps as context.
    Returns the full chain with step labels.
    """
    chain_depth = max(2, min(chain_depth, len(CHAIN_STEP_PROMPTS)))
    steps = CHAIN_STEP_PROMPTS[:chain_depth]

    chain: list[dict[str, str]] = []
    accumulated_context = ""
    content = [build_image_content(image_entry)]  # build once, reuse across steps

    for label, step_prompt in steps:
        prompt = f"{step_prompt}\n\nOriginal question: {question}"
        if accumulated_context:
            prompt = (
                f"PREVIOUS ANALYSIS:\n{accumulated_context}\n\n"
                f"---\n\n"
                f"{prompt}"
            )

        logger.info("Chain step '%s' running...", label)
        output = await call_vision_with_retry(content, prompt, model=model)
        logger.info("Chain step '%s' done (%d chars)", label, len(output))

        chain.append({"step": label, "output": output})
        accumulated_context += f"\n[{label}]\n{output}\n"

    return {
        "chain": chain,
        "final_answer": chain[-1]["output"] if chain else "",
        "steps_completed": len(chain),
    }


# ===================================================================
# Verification chain
# ===================================================================


async def run_verification_chain(
    image_entry: dict,
    claim: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Verify a claim against visual evidence using a critic agent.

    Pipeline: initial analysis → critic verification → final verdict.
    """
    # Step 1: Initial analysis of the relevant aspects
    analysis_prompt = (
        f"A claim has been made about this image: \"{claim}\"\n\n"
        f"Analyze the image thoroughly. Describe all visual elements relevant "
        f"to evaluating this claim. Be objective and detailed."
    )
    content = [build_image_content(image_entry)]
    analysis = await call_vision_with_retry(content, analysis_prompt, model=model)

    # Step 2: Critic verification
    critic_prompt = (
        f"CLAIM TO VERIFY: \"{claim}\"\n\n"
        f"INITIAL ANALYSIS:\n{analysis}\n\n"
        f"Now act as a critic. For this claim, report:\n"
        f"1) VERDICT: SUPPORTS / CONTRADICTS / INCONCLUSIVE\n"
        f"2) EVIDENCE: specific visual facts that support your verdict\n"
        f"3) COUNTER-EVIDENCE: any visual facts that contradict your verdict\n"
        f"4) CONFIDENCE: 1 (pure guess) to 5 (absolutely certain)\n"
        f"5) REASONING: explain your thought process"
    )
    critic_output = await call_vision_with_retry(content, critic_prompt, model=model)

    return {
        "claim": claim,
        "initial_analysis": analysis,
        "verification": critic_output,
    }


# ===================================================================
# Image comparison engine
# ===================================================================


async def run_comparison(
    image1_entry: dict,
    image2_entry: dict,
    question: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Compare two images with parallel analysis then cross-image synthesis."""

    async def _analyze(label: str, entry: dict) -> tuple[str, str]:
        prompt = (
            f"Analyze this image thoroughly. Focus on: objects, text, layout, colors, "
            f"and overall purpose. Be exhaustive. You are analyzing image '{label}' "
            f"for a comparison task."
        )
        content = [build_image_content(entry)]
        result = await call_vision_with_retry(content, prompt, model=model)
        return label, result

    # Parallel analysis of both images
    results: dict[str, str] = {}
    for coro in asyncio.as_completed([_analyze("A", image1_entry), _analyze("B", image2_entry)]):
        label, output = await coro
        results[label] = output

    # Cross-image comparison synthesis
    comparison_prompt = (
        f"Comparison question: {question}\n\n"
        f"=== IMAGE A ANALYSIS ===\n{results.get('A', 'N/A')}\n\n"
        f"=== IMAGE B ANALYSIS ===\n{results.get('B', 'N/A')}\n\n"
        f"Produce a structured comparison:\n"
        f"1) WHAT'S THE SAME — identical or very similar elements\n"
        f"2) WHAT'S DIFFERENT — objects, text, layout, colors, meaning\n"
        f"3) WHICH IS BETTER FOR... — if the question implies a preference\n"
        f"4) KEY INSIGHT — the most important difference and why it matters"
    )
    content = [build_image_content(image1_entry)]
    comparison = await call_vision_with_retry(content, comparison_prompt, model=model)

    return {
        "image_a_analysis": results.get("A", ""),
        "image_b_analysis": results.get("B", ""),
        "comparison": comparison,
    }


# ===================================================================
# Multi-scale progressive scan (exhaustive describe)
# ===================================================================


async def run_exhaustive_describe(
    image_entry: dict,
    question: str = "Describe everything visible in this image exhaustively.",
    grid_size: int = EXHAUSTIVE_GRID_SIZE,
    model: str | None = None,
) -> dict[str, Any]:
    """Multi-scale progressive scan: panorama → grid partition → per-zone detail → synthesis.

    Returns a comprehensive scene graph and narrative description.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_AGENTS)
    content = [build_image_content(image_entry)]

    # === Level 1: Panorama (full image overview) ===
    logger.info("Exhaustive scan: Level 1 — panorama")
    panorama = await call_vision_with_retry(
        content,
        f"{question}\n\nFirst, provide a broad overview: scene type, major elements, "
        f"overall layout, dominant colors, and general impression. Be comprehensive.",
        model=model,
    )

    # === Level 2: Grid partition analysis ===
    # For each grid cell, ask "what's in region (x1%,y1%) to (x2%,y2%)"
    zone_tasks = []
    for row in range(grid_size):
        for col in range(grid_size):
            x1 = col * 100 // grid_size
            y1 = row * 100 // grid_size
            x2 = (col + 1) * 100 // grid_size
            y2 = (row + 1) * 100 // grid_size
            zone_label = f"zone_r{row}_c{col}"

            async def _scan_zone(
                _label: str = zone_label,
                _x1: int = x1,
                _y1: int = y1,
                _x2: int = x2,
                _y2: int = y2,
            ) -> tuple[str, str]:
                async with semaphore:
                    zone_prompt = (
                        f"Focus ONLY on the region from ({_x1}%, {_y1}%) to ({_x2}%, {_y2}%) "
                        f"of the image (top-left to bottom-right). Describe EVERYTHING in this "
                        f"region in detail: objects, text, colors, shapes, and their exact "
                        f"positions within this region. Be exhaustive — this is a zoomed-in "
                        f"analysis of just this zone."
                    )
                    result = await call_vision_with_retry(content, zone_prompt, model=model)
                    logger.info("Zone %s done (%d chars)", _label, len(result))
                    return _label, result

            zone_tasks.append(_scan_zone())

    logger.info("Exhaustive scan: Level 2 — %d zones (%dx%d)", len(zone_tasks), grid_size, grid_size)
    zone_results: dict[str, str] = {}
    for coro in asyncio.as_completed(zone_tasks):
        label, output = await coro
        zone_results[label] = output

    # === Level 3: Cross-zone synthesis ===
    logger.info("Exhaustive scan: Level 3 — cross-zone synthesis")
    zone_text = "\n\n".join(
        f"=== {label} ===\n{output}" for label, output in sorted(zone_results.items())
    )
    synthesis_prompt = (
        f"PANORAMA OVERVIEW:\n{panorama}\n\n"
        f"ZONE-BY-ZONE DETAILED ANALYSIS:\n{zone_text}\n\n"
        f"SYNTHESIZE into a complete, unified description of the entire image. "
        f"Track objects that span multiple zones. Resolve contradictions. "
        f"Structure the output as:\n"
        f"1. SCENE SUMMARY (2-3 sentences)\n"
        f"2. COMPLETE OBJECT INVENTORY (every object, its position, and attributes)\n"
        f"3. ALL TEXT CONTENT (every text block, verbatim, with position)\n"
        f"4. LAYOUT & SPATIAL STRUCTURE\n"
        f"5. COLOR PALETTE (with approximate hex codes)\n"
        f"6. SEMANTIC INTERPRETATION\n"
        f"7. NOTABLE DETAILS (anything unusual or easily missed)"
    )
    synthesis = await call_vision_with_retry(content, synthesis_prompt, model=model)

    return {
        "panorama": panorama,
        "zones": zone_results,
        "grid_size": grid_size,
        "exhaustive_description": synthesis,
    }


# ===================================================================
# Focus region engine
# ===================================================================


async def run_focus_region(
    image_entry: dict,
    region_description: str,
    question: str = "Describe this specific region in extreme detail.",
    model: str | None = None,
) -> dict[str, Any]:
    """Analyze a specific region of the image at high detail.

    The region can be described semantically ("top right corner")
    or by coordinates ("x:10%, y:5%, w:30%, h:20%").
    """
    content = [build_image_content(image_entry)]

    # Step 1: Locate the region semantically
    locate_prompt = (
        f"A user wants to focus on this region: \"{region_description}\"\n\n"
        f"First, identify WHERE this region is in the image. Report the approximate "
        f"bounding box as (x%, y%, width%, height%) where (0,0) is top-left and "
        f"(100,100) is bottom-right. Then describe what you see in that specific region "
        f"in exhaustive detail."
    )
    region_analysis = await call_vision_with_retry(content, locate_prompt, model=model)

    # Step 2: High-resolution focused analysis
    focus_prompt = (
        f"REGION OF INTEREST: \"{region_description}\"\n\n"
        f"INITIAL LOCATION & SCAN:\n{region_analysis}\n\n"
        f"Now focus INTENSELY on just that region. {question}\n"
        f"Describe with maximum detail: every pixel, every character of text, "
        f"every color transition, every edge, every shadow. "
        f"Be as precise as possible about positions within this region. "
        f"Use percentages relative to the FULL image."
    )
    detail = await call_vision_with_retry(content, focus_prompt, model=model)

    return {
        "region": region_description,
        "location_and_scan": region_analysis,
        "detailed_view": detail,
    }


# ===================================================================
# Scene graph builder (utility for structured output)
# ===================================================================


def build_scene_graph_prompt(question: str) -> str:
    """Build a prompt that requests structured scene graph output."""
    return (
        f"{question}\n\n"
        f"OUTPUT FORMAT — Return a structured analysis with these sections:\n"
        f"## Scene Type\n"
        f"## Objects (for each: name, position as x%/y%/w%/h%, confidence high/medium/low)\n"
        f"## Text Content (for each: exact text, position as x%/y%)\n"
        f"## Spatial Relationships (e.g., 'button is above text field')\n"
        f"## Color Palette (hex codes with descriptions)\n"
        f"## Layout Structure\n"
        f"## Semantic Summary (2-3 sentences)\n"
        f"Be exhaustive and precise. Every object and text block matters."
    )


# ===================================================================
# Visual memory (in-process resource store with LRU eviction)
# ===================================================================

_MAX_MEMORY_ENTRIES = 64

_visual_memory: dict[str, dict[str, Any]] = {}
_access_order: list[str] = []  # LRU: front = most recent, back = least recent


def _hash_image_entry(entry: dict) -> str:
    """Create a stable hash for an image source entry."""
    raw = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _touch_lru(img_hash: str) -> None:
    """Move an entry to the front of the LRU list."""
    if img_hash in _access_order:
        _access_order.remove(img_hash)
    _access_order.insert(0, img_hash)


def memory_store(img_hash: str, key: str, data: Any) -> None:
    """Store an analysis result in visual memory with LRU eviction."""
    if img_hash not in _visual_memory:
        # Evict least-recently-used if over capacity
        while len(_visual_memory) >= _MAX_MEMORY_ENTRIES:
            if _access_order:
                evicted = _access_order.pop()
                _visual_memory.pop(evicted, None)
                logger.info("Visual memory evicted: %s (LRU)", evicted)
            else:
                break
        _visual_memory[img_hash] = {}
    _visual_memory[img_hash][key] = data
    _touch_lru(img_hash)
    logger.info("Visual memory stored: %s/%s (entries: %d)", img_hash, key, len(_visual_memory))


def memory_recall(img_hash: str, key: str | None = None) -> Any:
    """Recall analysis results from visual memory (marks as recently used)."""
    if img_hash not in _visual_memory:
        return None
    _touch_lru(img_hash)
    if key:
        return _visual_memory[img_hash].get(key)
    return _visual_memory[img_hash]


def memory_list_keys(img_hash: str) -> list[str]:
    """List all stored keys for an image hash."""
    if img_hash not in _visual_memory:
        return []
    return list(_visual_memory[img_hash].keys())


def memory_clear(img_hash: str | None = None) -> None:
    """Clear visual memory for a specific image or all images."""
    if img_hash:
        _visual_memory.pop(img_hash, None)
        if img_hash in _access_order:
            _access_order.remove(img_hash)
    else:
        _visual_memory.clear()
        _access_order.clear()
