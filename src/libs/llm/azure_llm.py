"""Azure OpenAI LLM 实现。"""

from typing import Any

import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse


class AzureLLM(BaseLLM):
    """Azure OpenAI LLM 实现。

    使用 Azure 的 OpenAI API 端点进行 API 密钥认证。
    """

    def __init__(self, config: LLMConfig):
        """初始化 Azure LLM。

        Args:
            config: 包含 api_key、base_url、model 的 LLM 配置。
                base_url 应该是完整的 Azure 端点（例如 https://xxx.openai.azure.com）。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。"""
        if self._client is None:
            if not self.config.api_key:
                raise ValueError("需要 Azure API 密钥")
            if not self.config.base_url:
                raise ValueError("需要 Azure base_url")

            headers = {
                "api-key": self.config.api_key,
                "Content-Type": "application/json",
            }
            self._client = httpx.Client(base_url=self.config.base_url, headers=headers, timeout=60.0)
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """向 Azure OpenAI API 发送聊天请求。"""
        self._validate_messages(messages)

        client = self._get_client()
        model = self.config.model

        payload: dict[str, Any] = {
            "messages": messages,
        }

        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature

        # Azure 使用 /chat/completions?api-version=2024-02-15-preview
        try:
            response = client.post(f"/chat/completions?api-version=2024-02-15-preview", json=payload)
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"]
            return LLMResponse(content=content, raw=data)

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Azure OpenAI API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Azure OpenAI API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Azure OpenAI API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_llm(config: LLMConfig) -> BaseLLM:
    """创建 Azure LLM 实例。"""
    return AzureLLM(config)