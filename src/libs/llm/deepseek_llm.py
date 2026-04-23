"""DeepSeek LLM 实现。"""

from typing import Any

import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse


class DeepSeekLLM(BaseLLM):
    """DeepSeek LLM 实现。

    支持具有 OpenAI 兼容接口的 DeepSeek API。
    """

    DEFAULT_BASE_URL = "https://api.deepseek.com/v1"

    def __init__(self, config: LLMConfig):
        """初始化 DeepSeek LLM。

        Args:
            config: 包含 api_key、model、base_url 等的 LLM 配置。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。"""
        if self._client is None:
            headers = {"Authorization": f"Bearer {self.config.api_key}"}
            base_url = self.config.base_url or self.DEFAULT_BASE_URL
            self._client = httpx.Client(base_url=base_url, headers=headers, timeout=60.0)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向 DeepSeek API 发送聊天请求。"""
        self._validate_messages(messages)

        client = self._get_client()
        model = self.config.model or "deepseek-chat"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }

        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature

        try:
            response = client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"]
            return LLMResponse(content=content, raw=data)

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"DeepSeek API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"DeepSeek API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"DeepSeek API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_llm(config: LLMConfig) -> BaseLLM:
    """创建 DeepSeek LLM 实例。"""
    return DeepSeekLLM(config)