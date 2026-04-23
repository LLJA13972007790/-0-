"""BatchProcessor单元测试。"""

import pytest
from dataclasses import dataclass, field
from typing import List, Optional, Any

from src.ingestion.embedding.batch_processor import (
    BatchProcessor,
    BatchProcessorFactory,
    BatchResult,
    ProcessingResult,
)


@dataclass
class MockChunk:
    """用于测试的模拟块。"""
    id: str
    text: str = "模拟文本内容"
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class MockDenseEncoder:
    """用于测试的模拟稠密编码器。"""

    def __init__(self):
        self.call_count = 0
        self.last_chunks = None
        self.dimension = 128

    def encode_batch(self, chunks: List) -> List:
        """模拟批量编码。"""
        self.call_count += 1
        self.last_chunks = chunks
        return [
            {"chunk_id": c.id, "vector": [0.1] * self.dimension}
            for c in chunks
        ]


class MockSparseEncoder:
    """用于测试的模拟稀疏编码器。"""

    def __init__(self):
        self.call_count = 0
        self.last_chunks = None

    def encode_batch(self, chunks: List) -> List:
        """模拟批量编码。"""
        self.call_count += 1
        self.last_chunks = chunks
        return [
            {"chunk_id": c.id, "term_weights": {"word": 0.5}}
            for c in chunks
        ]


class TestBatchProcessor:
    """BatchProcessor测试。"""

    def test_process_single_batch(self):
        """测试处理单个批次。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=10, dense_encoder=dense)

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
        ]

        result = processor.process(chunks)

        assert isinstance(result, ProcessingResult)
        assert result.total_chunks == 2
        assert result.total_batches == 1
        assert dense.call_count == 1

    def test_process_multiple_batches(self):
        """测试处理多个批次。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id=f"chunk_{i:03d}")
            for i in range(5)
        ]

        result = processor.process(chunks)

        # 5个块，批量大小=2 = 3个批次
        assert result.total_batches == 3
        assert result.total_chunks == 5
        assert dense.call_count == 3

    def test_batch_size_2_splits_5_into_3_batches(self):
        """测试特定情况：5个块，批量大小=2 = 3个批次。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id=f"chunk_{i:03d}")
            for i in range(5)
        ]

        result = processor.process(chunks)

        # 批次: [0,1], [2,3], [4]
        assert result.total_batches == 3
        assert len(result.batch_results[0].chunk_ids) == 2
        assert len(result.batch_results[1].chunk_ids) == 2
        assert len(result.batch_results[2].chunk_ids) == 1

    def test_chunk_order_preserved(self):
        """测试块顺序在批次间被保留。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
            MockChunk(id="chunk_003"),
        ]

        result = processor.process(chunks)

        # 连接所有块ID
        all_ids = []
        for batch in result.batch_results:
            all_ids.extend(batch.chunk_ids)

        assert all_ids == ["chunk_001", "chunk_002", "chunk_003"]

    def test_batch_results_have_correct_indices(self):
        """测试批次索引是连续的。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id=f"chunk_{i:03d}")
            for i in range(5)
        ]

        result = processor.process(chunks)

        indices = [b.batch_index for b in result.batch_results]
        assert indices == [0, 1, 2]

    def test_both_encoders_called(self):
        """测试稠密和稀疏编码器都被调用。"""
        dense = MockDenseEncoder()
        sparse = MockSparseEncoder()
        processor = BatchProcessor(
            batch_size=2,
            dense_encoder=dense,
            sparse_encoder=sparse
        )

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
            MockChunk(id="chunk_003"),
        ]

        result = processor.process(chunks)

        assert dense.call_count == 2  # 3个块/每批2个 = 2个批次
        assert sparse.call_count == 2

    def test_dense_encoder_not_required(self):
        """测试没有稠密编码器的处理。"""
        processor = BatchProcessor(batch_size=2)

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
        ]

        result = processor.process(chunks)

        assert result.total_chunks == 2
        # 应完成而不出错

    def test_sparse_encoder_not_required(self):
        """测试没有稀疏编码器的处理。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
        ]

        result = processor.process(chunks)

        assert result.total_chunks == 2
        assert dense.call_count == 1

    def test_duration_recorded(self):
        """测试批次持续时间被记录。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [MockChunk(id="chunk_001")]

        result = processor.process(chunks)

        assert result.batch_results[0].duration_seconds >= 0

    def test_total_duration_recorded(self):
        """测试总持续时间被记录。"""
        dense = MockDenseEncoder()
        processor = BatchProcessor(batch_size=2, dense_encoder=dense)

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
        ]

        result = processor.process(chunks)

        assert result.total_duration_seconds >= 0

    def test_get_batch_count(self):
        """测试批次计数计算。"""
        processor = BatchProcessor(batch_size=2)

        assert processor.get_batch_count(0) == 0
        assert processor.get_batch_count(1) == 1
        assert processor.get_batch_count(2) == 1
        assert processor.get_batch_count(3) == 2
        assert processor.get_batch_count(5) == 3


class TestBatchProcessorFactory:
    """BatchProcessorFactory测试。"""

    def test_create_with_defaults(self):
        """测试工厂创建带默认值的处理器。"""
        processor = BatchProcessorFactory.create()

        assert isinstance(processor, BatchProcessor)
        assert processor.batch_size == 100

    def test_create_with_custom_batch_size(self):
        """测试工厂创建带自定义批量大小的处理器。"""
        processor = BatchProcessorFactory.create(batch_size=50)

        assert processor.batch_size == 50

    def test_create_with_encoders(self):
        """测试工厂创建带编码器的处理器。"""
        dense = MockDenseEncoder()
        sparse = MockSparseEncoder()

        processor = BatchProcessorFactory.create(
            batch_size=25,
            dense_encoder=dense,
            sparse_encoder=sparse
        )

        assert processor.dense_encoder is dense
        assert processor.sparse_encoder is sparse


class TestBatchProcessorEdgeCases:
    """BatchProcessor边缘情况测试。"""

    def test_empty_chunks_list(self):
        """测试处理空块列表。"""
        processor = BatchProcessor(batch_size=2)

        result = processor.process([])

        assert result.total_chunks == 0
        assert result.total_batches == 0
        assert len(result.batch_results) == 0

    def test_exactly_batch_size_chunks(self):
        """测试处理正好批量大小的块。"""
        processor = BatchProcessor(batch_size=3)

        chunks = [
            MockChunk(id=f"chunk_{i:03d}")
            for i in range(3)
        ]

        result = processor.process(chunks)

        assert result.total_batches == 1
        assert result.total_chunks == 3

    def test_larger_than_batch_size(self):
        """测试处理超过批量大小的块。"""
        processor = BatchProcessor(batch_size=2)

        chunks = [
            MockChunk(id=f"chunk_{i:03d}")
            for i in range(10)
        ]

        result = processor.process(chunks)

        assert result.total_batches == 5
        assert result.total_chunks == 10

    def test_dense_encoder_failure_handled(self):
        """测试稠密编码器失败被优雅处理。"""

        class FailingDenseEncoder:
            def encode_batch(self, chunks):
                raise Exception("稠密编码失败")

        processor = BatchProcessor(
            batch_size=2,
            dense_encoder=FailingDenseEncoder()
        )

        chunks = [
            MockChunk(id="chunk_001"),
            MockChunk(id="chunk_002"),
        ]

        # 不应抛出，应完成并返回部分结果
        result = processor.process(chunks)

        assert result.total_chunks == 2