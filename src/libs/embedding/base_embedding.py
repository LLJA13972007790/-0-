"""Modular RAG MCP Server 的基础 Embedding 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class EmbeddingResult:
    """Embedding 操作的结果。"""

    vectors: list[list[float]]
    model: str
    dimension: int | None = None


class BaseEmbedding(ABC):
    """Embedding 提供者的抽象基类。

    所有 embedding 实现必须继承自此类并实现 embed() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的 embedding 提供者。
    """

    @abstractmethod
    def embed(
        self, texts: list[str], trace: Any | None = None
    ) -> EmbeddingResult:
        """为一组文本生成 embeddings。

        Args:
            texts: 要嵌入的文本字符串列表。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含向量和元数据的 EmbeddingResult。

        Raises:
            ValueError: 如果 texts 格式无效。
            RuntimeError: 如果 embedding 生成失败。
        """
        ...

    def _validate_inputs(self, texts: list[str]) -> None:
        """验证输入文本。

        Args:
            texts: 文本字符串列表。

        Raises:
            ValueError: 如果输入无效。
        """
        if not isinstance(texts, list):
            raise ValueError(
                f"texts 必须是列表, 收到 {type(texts).__name__}"
            )
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"texts[{i}] 必须是字符串, 收到 {type(text).__name__}"
                )

    def _get_dimension(self, vectors: list[list[float]]) -> int | None:
        """从向量获取维度。

        Args:
            vectors: Embedding 向量列表。

        Returns:
            Embedding 的维度，如果为空则返回 None。
        """
        if not vectors:
            return None
        return len(vectors[0])