"""
Demo: Multi-agent visual analysis — Kimi k2.5 via Moonshot API
Exercises: Multi-Agent | Chain Reasoning | Focus Region | Verification
"""
import asyncio
import logging
import os
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)

os.environ["VISION_API_KEY"] = "sk-K8qpB63A1bkYqM2v9NHjmYjSE4N3Utf9q1MXgSkEQ58d0ngq"
os.environ["VISION_API_URL"] = "https://zhiyunapi.cc/v1/chat/completions"
os.environ["VISION_MODEL"] = "gpt-5.4"
os.environ["HTTP_TIMEOUT"] = "300.0"
os.environ["MAX_CONCURRENT_AGENTS"] = "1"

from kimi_vision_mcp.vision import resolve_image_source, build_image_content, call_vision_with_retry
from kimi_vision_mcp.agents import (
    run_parallel_agents, run_reasoning_chain, run_focus_region,
    run_verification_chain, memory_list_keys, _hash_image_entry,
)

IMAGE_PATH = r"D:\MCP\71b7cd64-27ab-4b83-a47b-7cd93dadcb4f.png"
SEP = "=" * 72
THIN = "-" * 72


async def demo_quick_scan():
    print(f"\n{SEP}")
    print("TOOL 1/5: quick_scan_image — Fast 1-sentence overview")
    print(SEP)
    entry = resolve_image_source(image_path=IMAGE_PATH)
    content = [build_image_content(entry)]
    t0 = time.time()
    result = await call_vision_with_retry(
        content,
        "What is this image? Reply in 1 brief sentence. Be concise.",
    )
    print(f"[{time.time()-t0:.1f}s]  {result}")
    return result


async def demo_multi_agent():
    print(f"\n{SEP}")
    print("TOOL 2/5: multi_agent_analyze — 5 specialized agents + synthesis")
    print(SEP)
    entry = resolve_image_source(image_path=IMAGE_PATH)
    roles = ["object_detector", "text_extractor", "layout_analyzer", "color_stylist", "semantic_analyzer"]
    agent_results = {}
    t0 = time.time()
    for role in roles:
        print(f"\n[{time.time()-t0:.1f}s] Launching agent: {role}...")
        result = await run_parallel_agents(
            entry, "Analyze this image comprehensively. What do you see?", [role],
        )
        agent_results[role] = result["synthesis"]
        print(f"  [{time.time()-t0:.1f}s] {role} done ({len(result['synthesis'])} chars)")
        print(f"  {result['synthesis'][:300]}")
    print(f"\n[{(time.time()-t0):.1f}s] SYNTHESIZING all 5 agent findings...")
    syn_prompt = "Synthesize these 5 analyses into one comprehensive structured report:\n\n"
    for r, t in agent_results.items():
        syn_prompt += f"=== {r} ===\n{t[:500]}\n\n"
    final = await call_vision_with_retry([build_image_content(entry)], syn_prompt)
    print(f"\n{'='*60}\nFINAL SYNTHESIS:\n{'='*60}\n{final}")
    print(f"[Total multi-agent: {time.time()-t0:.1f}s]")
    return {"agents": agent_results, "synthesis": final}


async def demo_reasoning_chain():
    print(f"\n{SEP}")
    print("TOOL 3/5: reason_over_image — 4-step chain-of-thought")
    print(SEP)
    entry = resolve_image_source(image_path=IMAGE_PATH)
    t0 = time.time()
    result = await run_reasoning_chain(
        entry, "What is the content and purpose of this image?", chain_depth=4,
    )
    for step in result["chain"]:
        print(f"\n{'─'*50}\n[{time.time()-t0:.1f}s] STEP: {step['step']}\n{'─'*50}")
        print(step["output"][:600])
    print(f"\n[Chain reasoning: {time.time()-t0:.1f}s total]")
    return result


async def demo_focus():
    print(f"\n{SEP}")
    print("TOOL 4/5: focus_region — Zoom into a specific area")
    print(SEP)
    entry = resolve_image_source(image_path=IMAGE_PATH)
    t0 = time.time()
    result = await run_focus_region(
        entry, "the main content area",
        "Describe EVERYTHING in this region in extreme detail — text, layout, colors, elements.",
    )
    print(f"\nLOCATION & SCAN:")
    print(result["location_and_scan"][:600])
    print(f"\nHIGH-RES DETAIL:")
    print(result["detailed_view"][:800])
    print(f"[Focus region: {time.time()-t0:.1f}s]")
    return result


async def demo_verify():
    print(f"\n{SEP}")
    print("TOOL 5/5: verify_visual_claim — Self-verification with critic")
    print(SEP)
    entry = resolve_image_source(image_path=IMAGE_PATH)
    t0 = time.time()
    result = await run_verification_chain(
        entry, "This image contains text-based content, likely documentation or a technical interface.",
    )
    print(f"\nCLAIM: {result['claim']}")
    print(f"\nANALYSIS (first 500 chars):\n{result['initial_analysis'][:500]}")
    print(f"\nCRITIC VERDICT:\n{result['verification'][:800]}")
    print(f"[Verification: {time.time()-t0:.1f}s]")
    return result


async def main():
    print(f"\n{'#'*72}")
    print(f"#  kimi_vision_mcp — Visual Prosthesis MCP Server")
    print(f"#  Model: gpt-5.4 | API: zhiyunapi.cc")
    print(f"#  Image: {Path(IMAGE_PATH).name}")
    print(f"#  10 MCP tools | 7 agent roles | 4 orchestration patterns")
    print(f"{'#'*72}")

    total = time.time()
    await demo_quick_scan()
    await demo_multi_agent()
    await demo_reasoning_chain()
    await demo_focus()
    await demo_verify()
    elapsed = time.time() - total

    entry = resolve_image_source(image_path=IMAGE_PATH)
    keys = memory_list_keys(_hash_image_entry(entry))
    print(f"\n{SEP}")
    print(f"ALL 5 DEMOS COMPLETE — {elapsed:.1f}s total")
    print(f"Visual memory keys stored: {keys}")
    print(f"Orchestration patterns: Multi-Agent ✓ | Chain Reasoning ✓ | Focus ✓ | Verify ✓")
    print(SEP)


if __name__ == "__main__":
    asyncio.run(main())
