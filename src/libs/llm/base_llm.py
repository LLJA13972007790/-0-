"""Modular RAG MCP Server 的基础 LLM 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    """标准化的 LLM 响应对象。"""

    content: str
    raw: Any | None = None


class BaseLLM(ABC):
    """LLM 提供者的抽象基类。

    所有 LLM 实现必须继承自此类并实现 chat() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的 LLM 提供者。
    """

    @abstractmethod
    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向 LLM 发送聊天请求。

        Args:
            messages: 包含 'role' 和 'content' 键的消息字典列表。
                示例: [{"role": "user", "content": "Hello!"}]

        Returns:
            包含模型回复内容的 LLMResponse。

        Raises:
            ValueError: 如果消息格式无效。
            RuntimeError: 如果 API 调用失败。
        """
        ...

    def _validate_messages(self, messages: list[dict[str, str]]) -> None:
        """验证消息格式。

        Args:
            messages: 消息字典列表。

        Raises:
            ValueError: 如果消息格式无效。
        """
        if not isinstance(messages, list):
            raise ValueError(
                f"messages 必须是列表, 收到 {type(messages).__name__}"
            )
        if not messages:
            raise ValueError("messages 不能为空")

        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                raise ValueError(
                    f"messages[{i}] 必须是字典, 收到 {type(msg).__name__}"
                )
            if "role" not in msg:
                raise ValueError(f"messages[{i}] 缺少必需的 'role' 字段")
            if "content" not in msg:
                raise ValueError(
                    f"messages[{i}] 缺少必需的 'content' 字段"
                )
            if not isinstance(msg["content"], str):
                raise ValueError(
                    f"messages[{i}]['content'] 必须是 str, 收到 "
                    f"{type(msg['content']).__name__}"
                )