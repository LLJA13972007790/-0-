"""用于编排块编码的批处理器。

此模块实现块的批量处理，协调密集和稀疏编码，
并提供计时和追踪支持。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
import time
import logging


logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    """处理单个批次的结果。

    Attributes:
        batch_index: 批次的索引。
        chunk_ids: 此批次中块的 ID。
        dense_results: 密集编码结果（如果适用）。
        sparse_results: 稀疏编码结果（如果适用）。
        duration_seconds: 处理此批次所用的时间。
    """

    batch_index: int
    chunk_ids: List[str]
    dense_results: Any = None
    sparse_results: Any = None
    duration_seconds: float = 0.0


@dataclass
class ProcessingResult:
    """处理所有批次的结果。

    Attributes:
        total_chunks: 处理的块总数。
        total_batches: 批次的总数。
        batch_results: 每个批次的 BatchResult 列表。
        total_duration_seconds: 总处理时间。
    """

    total_chunks: int
    total_batches: int
    batch_results: List[BatchResult] = field(default_factory=list)
    total_duration_seconds: float = 0.0


class BatchProcessor:
    """编排块的批量编码的处理器。

    处理器将块分成批次并驱动密集和稀疏编码，
    收集计时信息。

    Attributes:
        batch_size: 每批的块数。
        dense_encoder: 可选的密集编码器。
        sparse_encoder: 可选的稀疏编码器。
    """

    def __init__(
        self,
        batch_size: int = 100,
        dense_encoder: Optional[Any] = None,
        sparse_encoder: Optional[Any] = None
    ):
        """初始化 BatchProcessor。

        Args:
            batch_size: 每批的块数（默认：100）。
            dense_encoder: 可选的用于 embeddings 的密集编码器。
            sparse_encoder: 可选的用于 BM25 的稀疏编码器。
        """
        self.batch_size = batch_size
        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder

    def process(self, chunks: List) -> ProcessingResult:
        """批量处理所有块。

        Args:
            chunks: 要处理的块列表。

        Returns:
            包含所有批次结果和计时的 ProcessingResult。
        """
        total_start = time.time()
        batch_results = []
        total_chunks = 0

        for batch_index, batch_info in enumerate(self._create_batches(chunks)):
            batch_result = self._process_batch(batch_index, batch_info)
            batch_results.append(batch_result)
            total_chunks += len(batch_result.chunk_ids)

        total_duration = time.time() - total_start

        return ProcessingResult(
            total_chunks=total_chunks,
            total_batches=len(batch_results),
            batch_results=batch_results,
            total_duration_seconds=total_duration
        )

    def _create_batches(self, chunks: List) -> List[Dict[str, Any]]:
        """将块分成批次。

        Args:
            chunks: 所有块的列表。

        Returns:
            批次字典列表。
        """
        batches = []
        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i:i + self.batch_size]
            batches.append({
                "chunks": batch_chunks,
                "start_index": i
            })
        return batches

    def _process_batch(self, batch_index: int, batch: Dict[str, Any]) -> BatchResult:
        """处理单个批次。

        Args:
            batch_index: 此批次的索引。
            batch: 包含块的批次字典。

        Returns:
            此批次的 BatchResult。
        """
        start_time = time.time()
        chunks = batch["chunks"]

        dense_results = None
        sparse_results = None

        # 如果有密集编码器则进行编码
        if self.dense_encoder:
            try:
                dense_results = self.dense_encoder.encode_batch(chunks)
            except Exception as e:
                logger.error(f"批次 {batch_index} 的密集编码失败: {e}")

        # 如果有稀疏编码器则进行编码
        if self.sparse_encoder:
            try:
                sparse_results = self.sparse_encoder.encode_batch(chunks)
            except Exception as e:
                logger.error(f"批次 {batch_index} 的稀疏编码失败: {e}")

        duration = time.time() - start_time

        return BatchResult(
            batch_index=batch_index,
            chunk_ids=[c.id for c in chunks],
            dense_results=dense_results,
            sparse_results=sparse_results,
            duration_seconds=duration
        )

    def get_batch_count(self, total_chunks: int) -> int:
        """计算给定块数量的批次数量。

        Args:
            total_chunks: 块的总数。

        Returns:
            批次数。
        """
        return (total_chunks + self.batch_size - 1) // self.batch_size


class BatchProcessorFactory:
    """用于创建 BatchProcessor 实例的工厂类。"""

    @staticmethod
    def create(
        batch_size: int = 100,
        dense_encoder: Optional[Any] = None,
        sparse_encoder: Optional[Any] = None
    ) -> BatchProcessor:
        """创建 BatchProcessor 实例。

        Args:
            batch_size: 批大小。
            dense_encoder: 可选的密集编码器。
            sparse_encoder: 可选的稀疏编码器。

        Returns:
            配置好的 BatchProcessor 实例。
        """
        return BatchProcessor(
            batch_size=batch_size,
            dense_encoder=dense_encoder,
            sparse_encoder=sparse_encoder
        )