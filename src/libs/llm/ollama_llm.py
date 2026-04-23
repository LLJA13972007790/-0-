"""Ollama LLM 实现，用于本地模型。"""

from typing import Any

import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse


class OllamaLLM(BaseLLM):
    """用于本地模型的 Ollama LLM 实现。

    与本地运行的 Ollama 服务器通信。
    """

    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(self, config: LLMConfig):
        """初始化 Ollama LLM。

        Args:
            config: 包含 base_url、model 等的 LLM 配置。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。

        Returns:
            配置好的 httpx.Client 实例。
        """
        if self._client is None:
            base_url = self.config.base_url or self.DEFAULT_BASE_URL
            self._client = httpx.Client(base_url=base_url, timeout=120.0)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向 Ollama 服务器发送聊天请求。

        Args:
            messages: 包含 'role' 和 'content' 的消息字典列表。

        Returns:
            包含模型回复的 LLMResponse。

        Raises:
            ValueError: 如果消息格式无效。
            RuntimeError: 如果 API 调用失败。
        """
        self._validate_messages(messages)

        client = self._get_client()
        model = self.config.model or "llama2"

        # 为 Ollama 的 /api/chat 端点构建请求载荷
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }

        if self.config.temperature is not None:
            payload["options"] = {"temperature": self.config.temperature}

        try:
            response = client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

            content = data["message"]["content"]
            return LLMResponse(content=content, raw=data)

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Ollama API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Ollama API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Ollama API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_llm(config: LLMConfig) -> BaseLLM:
    """创建 Ollama LLM 实例。

    Args:
        config: LLM 配置。

    Returns:
        OllamaLLM 实例。
    """
    return OllamaLLM(config)