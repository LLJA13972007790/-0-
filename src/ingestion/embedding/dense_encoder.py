"""用于从块生成密集 embeddings 的密集编码器。

此模块实现使用 embedding 模型通过 BaseEmbedding 接口
将块编码为密集向量的功能。
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import logging

from src.ingestion.models import Chunk
from src.libs.embedding.base_embedding import BaseEmbedding


logger = logging.getLogger(__name__)


@dataclass
class DenseEncodingResult:
    """密集编码操作的结果。

    Attributes:
        chunk_id: 编码块的 ID。
        vector: 密集 embedding 向量。
        metadata: 附加的编码元数据。
    """

    chunk_id: str
    vector: List[float]
    metadata: Dict[str, Any]


@dataclass
class BatchEncodingResult:
    """批量编码操作的结果。

    Attributes:
        results: 每个块的 DenseEncodingResult 列表。
        total_chunks: 编码的块总数。
        failed_chunks: 编码失败的块 ID 列表。
    """

    results: List[DenseEncodingResult]
    total_chunks: int
    failed_chunks: List[str]


class DenseEncoder:
    """使用 embeddings 将块转换为密集向量的编码器。

    此编码器接收块并使用配置的 BaseEmbedding 实现
    生成密集 embedding 向量。

    Attributes:
        embedding_client: 用于编码的 embedding 客户端。
        batch_size: 每批编码的块数。
    """

    def __init__(
        self,
        embedding_client: BaseEmbedding,
        batch_size: int = 100
    ):
        """初始化 DenseEncoder。

        Args:
            embedding_client: 用于编码的 BaseEmbedding 实例。
            batch_size: 每批的块数（默认 100）。
        """
        self.embedding_client = embedding_client
        self.batch_size = batch_size

    def encode(self, chunk: Chunk) -> DenseEncodingResult:
        """将单个块编码为密集向量。

        Args:
            chunk: 要编码的块。

        Returns:
            带有 embedding 向量的 DenseEncodingResult。

        Raises:
            ValueError: 如果块文本为空。
        """
        if not chunk.text or not chunk.text.strip():
            raise ValueError(f"无法编码空块: {chunk.id}")

        try:
            result = self.embedding_client.embed([chunk.text])
            vector = result.vectors[0]

            return DenseEncodingResult(
                chunk_id=chunk.id,
                vector=vector,
                metadata={
                    "chunk_id": chunk.id,
                    "text_length": len(chunk.text),
                    "model": result.model,
                }
            )

        except Exception as e:
            logger.error(f"编码块 {chunk.id} 失败: {e}")
            raise

    def encode_batch(self, chunks: List[Chunk]) -> BatchEncodingResult:
        """将多个块编码为密集向量。

        Args:
            chunks: 要编码的块列表。

        Returns:
            包含所有 embeddings 的 BatchEncodingResult。
        """
        results = []
        failed_chunks = []

        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batch_results, batch_failures = self._encode_batch_internal(batch)
            results.extend(batch_results)
            failed_chunks.extend(batch_failures)

        return BatchEncodingResult(
            results=results,
            total_chunks=len(chunks),
            failed_chunks=failed_chunks
        )

    def _encode_batch_internal(
        self,
        chunks: List[Chunk]
    ) -> tuple[List[DenseEncodingResult], List[str]]:
        """带错误处理的内部批量编码。

        Args:
            chunks: 要编码的块批次。

        Returns:
            （成功结果，失败块 ID）的元组。
        """
        results = []
        failed_chunks = []

        # 过滤空块
        valid_chunks = []
        for chunk in chunks:
            if chunk.text and chunk.text.strip():
                valid_chunks.append(chunk)
            else:
                failed_chunks.append(chunk.id)

        if not valid_chunks:
            return results, failed_chunks

        try:
            # 获取批量编码的文本
            texts = [chunk.text for chunk in valid_chunks]

            # 使用 embedding 客户端的 embed 方法
            embed_result = self.embedding_client.embed(texts)
            vectors = embed_result.vectors

            # 创建结果
            for chunk, vector in zip(valid_chunks, vectors):
                results.append(DenseEncodingResult(
                    chunk_id=chunk.id,
                    vector=vector,
                    metadata={
                        "chunk_id": chunk.id,
                        "text_length": len(chunk.text),
                        "model": embed_result.model,
                    }
                ))

        except Exception as e:
            logger.error(f"批量编码失败: {e}")
            # 将批次中的所有块标记为失败
            for chunk in valid_chunks:
                failed_chunks.append(chunk.id)

        return results, failed_chunks

    def get_embedding_dimension(self) -> int:
        """获取此编码器生成的 embeddings 的维度。

        Returns:
            embedding 维度，如果未知则返回 -1。
        """
        if hasattr(self.embedding_client, "dimension"):
            return self.embedding_client.dimension
        return -1


class DenseEncoderFactory:
    """用于创建 DenseEncoder 实例的工厂类。"""

    @staticmethod
    def create(
        embedding_client: BaseEmbedding,
        batch_size: int = 100
    ) -> DenseEncoder:
        """创建 DenseEncoder 实例。

        Args:
            embedding_client: BaseEmbedding 实例。
            batch_size: 编码的批大小。

        Returns:
            配置好的 DenseEncoder 实例。
        """
        return DenseEncoder(
            embedding_client=embedding_client,
            batch_size=batch_size
        )