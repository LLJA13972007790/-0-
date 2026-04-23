"""兼容 OpenAI 的 LLM 实现。"""

from typing import Any

import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse


class OpenAILLM(BaseLLM):
    """兼容 OpenAI 的 LLM 实现。

    支持 OpenAI、Azure OpenAI、DeepSeek 及其他兼容 OpenAI 的 API。
    """

    def __init__(self, config: LLMConfig):
        """初始化 OpenAI LLM。

        Args:
            config: 包含 provider、model、api_key、base_url 的 LLM 配置。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。

        Returns:
            配置好的 httpx.Client 实例。
        """
        if self._client is None:
            headers = {"Authorization": f"Bearer {self.config.api_key}"}
            base_url = self.config.base_url or "https://api.openai.com/v1"
            self._client = httpx.Client(base_url=base_url, headers=headers, timeout=60.0)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向兼容 OpenAI 的 API 发送聊天请求。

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
        model = self.config.model

        # 构建请求载荷
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }

        # 添加可选参数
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
                f"OpenAI API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"OpenAI API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"OpenAI API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_llm(config: LLMConfig) -> BaseLLM:
    """创建兼容 OpenAI 的 LLM 实例。

    Args:
        config: LLM 配置。

    Returns:
        OpenAILLM 实例。
    """
    return OpenAILLM(config)