"""Modular RAG MCP Server - 主入口点。"""

import sys
from pathlib import Path

# 将 src 添加到导入路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.settings import load_settings


def main() -> None:
    """MCP 服务器的主入口点。"""
    try:
        settings = load_settings()
        print("Modular RAG MCP Server")
        print(f"  LLM 提供者: {settings.llm.provider}")
        print(f"  Embedding 提供者: {settings.embedding.provider}")
        print(f"  向量存储: {settings.vector_store.provider}")
        print()
        print("使用 'python -m mcp_server.server' 启动 MCP 服务器。")
    except FileNotFoundError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()