"""Anthropic Claude LLM 实现。"""

from typing import Any

import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse


class ClaudeLLM(BaseLLM):
    """Anthropic Claude LLM 实现。

    支持 Claude API 的聊天和流式功能。
    """

    DEFAULT_BASE_URL = "https://api.anthropic.com/v1"

    def __init__(self, config: LLMConfig):
        """初始化 Claude LLM。

        Args:
            config: 包含 api_key、model、base_url 等的 LLM 配置。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。

        Returns:
            配置好的 httpx.Client 实例。
        """
        if self._client is None:
            headers = {
                "x-api-key": self.config.api_key or "",
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            base_url = self.config.base_url or self.DEFAULT_BASE_URL
            self._client = httpx.Client(base_url=base_url, headers=headers, timeout=60.0)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向 Claude API 发送聊天请求。

        Args:
            messages: 包含 'role' 和 'content' 的消息字典列表。
                注意: Claude 使用 'assistant' 角色，而不是 'model'。

        Returns:
            包含模型回复的 LLMResponse。

        Raises:
            ValueError: 如果消息格式无效。
            RuntimeError: 如果 API 调用失败。
        """
        self._validate_messages(messages)

        client = self._get_client()
        model = self.config.model or "claude-3-haiku-20240307"

        # 将消息转换为 Claude 格式
        # Claude 使用 system、user、assistant 角色
        claude_messages = []
        for msg in messages:
            role = msg["role"]
            if role == "model":
                role = "assistant"
            claude_messages.append({"role": role, "content": msg["content"]})

        # 构建请求载荷
        payload: dict[str, Any] = {
            "model": model,
            "messages": claude_messages,
            "max_tokens": 1024,
        }

        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature

        try:
            response = client.post("/messages", json=payload)
            response.raise_for_status()
            data = response.json()

            content = data["content"][0]["text"]
            return LLMResponse(content=content, raw=data)

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Claude API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Claude API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Claude API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_llm(config: LLMConfig) -> BaseLLM:
    """创建 Claude LLM 实例。

    Args:
        config: LLM 配置。

    Returns:
        ClaudeLLM 实例。
    """
    return ClaudeLLM(config)