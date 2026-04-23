"""OpenAI Embedding 实现。"""

from typing import Any

import httpx

from src.core.settings import EmbeddingConfig
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingResult


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI 文本 embedding 实现。

    支持 text-embedding-3 模型及其他兼容 OpenAI 的 embeddings。
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    DEFAULT_MODEL = "text-embedding-3-small"

    def __init__(self, config: EmbeddingConfig):
        """初始化 OpenAI Embedding。

        Args:
            config: 包含 api_key、model、base_url 等的 Embedding 配置。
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

    def embed(self, texts: list[str], trace: Any | None = None) -> EmbeddingResult:
        """使用 OpenAI API 为文本生成 embeddings。

        Args:
            texts: 要嵌入的文本字符串列表。
            trace: 可选的追踪上下文。

        Returns:
            包含向量和元数据的 EmbeddingResult。

        Raises:
            ValueError: 如果 texts 格式无效。
            RuntimeError: 如果 API 调用失败。
        """
        self._validate_inputs(texts)

        if not texts:
            return EmbeddingResult(vectors=[], model=self.config.model)

        client = self._get_client()
        model = self.config.model or self.DEFAULT_MODEL

        payload = {
            "model": model,
            "input": texts,
        }

        try:
            response = client.post("/embeddings", json=payload)
            response.raise_for_status()
            data = response.json()

            vectors = [item["embedding"] for item in data["data"]]
            dimension = len(vectors[0]) if vectors else None

            return EmbeddingResult(
                vectors=vectors,
                model=model,
                dimension=dimension,
            )

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"OpenAI Embedding API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"OpenAI Embedding API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"OpenAI Embedding API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_embedding(config: EmbeddingConfig) -> BaseEmbedding:
    """创建 OpenAI Embedding 实例。"""
    return OpenAIEmbedding(config)