"""Modular RAG MCP Server 的可观测性日志工具。

提供 Modular RAG MCP Server 的结构化日志记录能力。
日志写入 stderr 以避免污染 MCP stdout 通信。
"""

import logging
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """获取配置的日志记录器实例。

    Args:
        name: 日志记录器名称（通常是调用模块的 __name__）。
        level: 作为字符串的日志级别（DEBUG, INFO, WARNING, ERROR, CRITICAL）。

    Returns:
        配置好的日志记录器实例。
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger