"""DenseEncoder单元测试。"""

import pytest
from unittest.mock import Mock, MagicMock
from dataclasses import dataclass

from src.ingestion.models import Chunk
from src.ingestion.embedding.dense_encoder import (
    DenseEncoder,
    DenseEncoderFactory,
    DenseEncodingResult,
    BatchEncodingResult,
)


class MockEmbeddingClient:
    """用于测试的模拟embedding客户端。"""

    def __init__(self, dimension: int = 128, model: str = "test-model"):
        self.dimension = dimension
        self.model = model
        self.call_count = 0
        self.last_texts = None

    def embed(self, texts: list) -> "MockEmbedResult":
        """模拟embed方法。"""
        self.call_count += 1
        self.last_texts = texts
        return MockEmbedResult(
            vectors=[[0.1] * self.dimension for _ in texts],
            model=self.model,
            dimension=self.dimension
        )


@dataclass
class MockEmbedResult:
    """模拟embedding结果。"""
    vectors: list
    model: str
    dimension: int = None


class TestDenseEncoder:
    """DenseEncoder测试。"""

    def test_encode_single_chunk(self):
        """测试编码单个块。"""
        mock_client = MockEmbeddingClient(dimension=128)
        encoder = DenseEncoder(embedding_client=mock_client)

        chunk = Chunk(
            id="chunk_001",
            text="这是一个测试块。",
            metadata={}
        )

        result = encoder.encode(chunk)

        assert isinstance(result, DenseEncodingResult)
        assert result.chunk_id == "chunk_001"
        assert len(result.vector) == 128
        assert mock_client.call_count == 1

    def test_encode_batch(self):
        """测试批量编码块。"""
        mock_client = MockEmbeddingClient(dimension=256)
        encoder = DenseEncoder(embedding_client=mock_client, batch_size=10)

        chunks = [
            Chunk(id=f"chunk_{i:03d}", text=f"块文本 {i}。", metadata={})
            for i in range(5)
        ]

        result = encoder.encode_batch(chunks)

        assert isinstance(result, BatchEncodingResult)
        assert result.total_chunks == 5
        assert len(result.results) == 5
        assert len(result.failed_chunks) == 0

    def test_encode_batch_respects_batch_size(self):
        """测试批量大小在编码期间被遵守。"""
        mock_client = MockEmbeddingClient(dimension=128)
        encoder = DenseEncoder(embedding_client=mock_client, batch_size=2)

        chunks = [
            Chunk(id=f"chunk_{i:03d}", text=f"块文本 {i}。", metadata={})
            for i in range(5)
        ]

        encoder.encode_batch(chunks)

        # 5个块，批量大小2 = 3个批次 (2, 2, 1)
        assert mock_client.call_count == 3

    def test_vector_count_matches_chunk_count(self):
        """测试输出向量数量匹配输入块数量。"""
        mock_client = MockEmbeddingClient(dimension=64)
        encoder = DenseEncoder(embedding_client=mock_client)

        chunks = [
            Chunk(id="chunk_001", text="第一个块。", metadata={}),
            Chunk(id="chunk_002", text="第二个块。", metadata={}),
            Chunk(id="chunk_003", text="第三个块。", metadata={}),
        ]

        result = encoder.encode_batch(chunks)

        assert len(result.results) == 3
        assert all(isinstance(r.vector, list) for r in result.results)

    def test_vector_dimension_consistent(self):
        """测试所有向量具有一致的维度。"""
        dimension = 512
        mock_client = MockEmbeddingClient(dimension=dimension)
        encoder = DenseEncoder(embedding_client=mock_client)

        chunks = [
            Chunk(id="chunk_001", text="第一个块。", metadata={}),
            Chunk(id="chunk_002", text="第二个块。", metadata={}),
        ]

        result = encoder.encode_batch(chunks)

        for r in result.results:
            assert len(r.vector) == dimension

    def test_encode_empty_chunk_raises_error(self):
        """测试编码空块抛出ValueError。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        chunk = Chunk(
            id="empty_chunk",
            text="",
            metadata={}
        )

        with pytest.raises(ValueError):
            encoder.encode(chunk)

    def test_encode_whitespace_chunk_raises_error(self):
        """测试编码纯空白块抛出ValueError。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        chunk = Chunk(
            id="whitespace_chunk",
            text="   ",
            metadata={}
        )

        with pytest.raises(ValueError):
            encoder.encode(chunk)

    def test_batch_encode_filters_empty_chunks(self):
        """测试批量编码过滤空块。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        chunks = [
            Chunk(id="valid_001", text="有效块。", metadata={}),
            Chunk(id="empty_001", text="", metadata={}),
            Chunk(id="valid_002", text="另一个有效。", metadata={}),
        ]

        result = encoder.encode_batch(chunks)

        # 应只编码2个有效块
        assert len(result.results) == 2
        # 应跟踪1个失败的块
        assert len(result.failed_chunks) == 1
        assert "empty_001" in result.failed_chunks

    def test_get_embedding_dimension(self):
        """测试获取embedding维度。"""
        dimension = 384
        mock_client = MockEmbeddingClient(dimension=dimension)
        encoder = DenseEncoder(embedding_client=mock_client)

        assert encoder.get_embedding_dimension() == dimension

    def test_encode_result_metadata(self):
        """测试编码结果包含元数据。"""
        mock_client = MockEmbeddingClient(model="test-embedder-v1")
        encoder = DenseEncoder(embedding_client=mock_client)

        chunk = Chunk(
            id="meta_chunk",
            text="带元数据测试的块。",
            metadata={}
        )

        result = encoder.encode(chunk)

        assert result.metadata["chunk_id"] == "meta_chunk"
        assert result.metadata["text_length"] > 0
        assert result.metadata["model"] == "test-embedder-v1"


class TestDenseEncoderFactory:
    """DenseEncoderFactory测试。"""

    def test_create_encoder(self):
        """测试工厂创建编码器。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoderFactory.create(mock_client)

        assert isinstance(encoder, DenseEncoder)
        assert encoder.embedding_client is mock_client

    def test_create_with_custom_batch_size(self):
        """测试工厂创建带自定义批量大小的编码器。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoderFactory.create(mock_client, batch_size=50)

        assert encoder.batch_size == 50


class TestDenseEncoderEdgeCases:
    """DenseEncoder边缘情况测试。"""

    def test_single_chunk_in_batch(self):
        """测试单个块的批量编码。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        chunks = [
            Chunk(id="single", text="单个块。", metadata={})
        ]

        result = encoder.encode_batch(chunks)

        assert len(result.results) == 1
        assert result.total_chunks == 1
        assert len(result.failed_chunks) == 0

    def test_empty_batch(self):
        """测试空列表的批量编码。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        result = encoder.encode_batch([])

        assert len(result.results) == 0
        assert result.total_chunks == 0
        assert len(result.failed_chunks) == 0

    def test_batch_results_preserve_order(self):
        """测试批量结果保留块顺序。"""
        mock_client = MockEmbeddingClient()
        encoder = DenseEncoder(embedding_client=mock_client)

        chunks = [
            Chunk(id="first", text="第一个块。", metadata={}),
            Chunk(id="second", text="第二个块。", metadata={}),
            Chunk(id="third", text="第三个块。", metadata={}),
        ]

        result = encoder.encode_batch(chunks)

        assert [r.chunk_id for r in result.results] == ["first", "second", "third"]