"""kimi_vision_mcp — Visual prosthesis for blind LLMs.

Usage:
    python -m kimi_vision_mcp.server          # Start the MCP server directly
    python -c "from kimi_vision_mcp import get_mcp; mcp = get_mcp()"
"""


def get_mcp():
    """Lazy-load the MCP server instance."""
    from kimi_vision_mcp.server import mcp

    return mcp


__all__ = ["get_mcp"]
