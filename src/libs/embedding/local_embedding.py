"""用于 BGE/Ollama 的本地 Embedding 实现。"""

from typing import Any

import httpx

from src.core.settings import EmbeddingConfig
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingResult


class LocalEmbedding(BaseEmbedding):
    """用于 BGE/Ollama 的本地 embedding 实现。

    与本地 embedding 服务器或 Ollama 通信。
    """

    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(self, config: EmbeddingConfig):
        """初始化本地 Embedding。

        Args:
            config: 包含 base_url、model 等的 Embedding 配置。
        """
        self.config = config
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """获取或创建 HTTP 客户端。"""
        if self._client is None:
            base_url = self.config.base_url or self.DEFAULT_BASE_URL
            self._client = httpx.Client(base_url=base_url, timeout=120.0)
        return self._client

    def embed(self, texts: list[str], trace: Any | None = None) -> EmbeddingResult:
        """使用本地 Ollama/BGE 服务器生成 embeddings。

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
            return EmbeddingResult(vectors=[], model=self.config.model or "local")

        client = self._get_client()
        model = self.config.model or "bge-en"

        # 尝试 Ollama 的 /api/embeddings 端点
        payload = {
            "model": model,
            "input": texts[0] if len(texts) == 1 else texts,
        }

        # 如果有多个文本且不支持批量，逐个处理
        if len(texts) > 1:
            vectors = []
            for text in texts:
                single_payload = {"model": model, "input": text}
                try:
                    response = client.post("/api/embeddings", json=single_payload)
                    response.raise_for_status()
                    data = response.json()
                    vectors.append(data["embedding"])
                except httpx.HTTPStatusError as e:
                    raise RuntimeError(
                        f"本地 Embedding API 错误: {e.response.status_code} - {e.response.text}"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"本地 Embedding API 调用失败: {e}") from e

            dimension = len(vectors[0]) if vectors else None
            return EmbeddingResult(
                vectors=vectors,
                model=model,
                dimension=dimension,
            )

        try:
            response = client.post("/api/embeddings", json=payload)
            response.raise_for_status()
            data = response.json()

            vectors = [data["embedding"]]
            dimension = len(vectors[0]) if vectors else None

            return EmbeddingResult(
                vectors=vectors,
                model=model,
                dimension=dimension,
            )

        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"本地 Embedding API 错误: {e.response.status_code} - {e.response.text}"
            ) from e
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"本地 Embedding API 响应格式无效: {e}") from e
        except Exception as e:
            raise RuntimeError(f"本地 Embedding API 调用失败: {e}") from e

    def close(self) -> None:
        """关闭 HTTP 客户端。"""
        if self._client:
            self._client.close()
            self._client = None


def create_embedding(config: EmbeddingConfig) -> BaseEmbedding:
    """创建本地 Embedding 实例。"""
    return LocalEmbedding(config)