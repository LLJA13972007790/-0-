"""Modular RAG MCP Server - Main Entry Point."""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.settings import load_settings


def main() -> None:
    """Main entry point for the MCP Server."""
    try:
        settings = load_settings()
        print("Modular RAG MCP Server")
        print(f"  LLM provider: {settings.llm.provider}")
        print(f"  Embedding provider: {settings.embedding.provider}")
        print(f"  Vector store: {settings.vector_store.provider}")
        print()
        print("Use 'python -m mcp_server.server' to start the MCP server.")
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()