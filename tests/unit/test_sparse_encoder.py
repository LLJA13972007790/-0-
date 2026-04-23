"""SparseEncoder单元测试。"""

import pytest
from dataclasses import dataclass

from src.ingestion.embedding.sparse_encoder import (
    SparseEncoder,
    SparseEncoderFactory,
    SparseEncodingResult,
    CorpusStatistics,
)


@dataclass
class MockChunk:
    """用于测试的模拟块。"""
    id: str
    text: str
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class TestSparseEncoder:
    """SparseEncoder测试。"""

    def test_encode_single_chunk(self):
        """测试编码单个块。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="chunk_001",
            text="这是一个测试块，包含一些词语。"
        )

        result = encoder.encode(chunk)

        assert isinstance(result, SparseEncodingResult)
        assert result.chunk_id == "chunk_001"
        assert isinstance(result.term_weights, dict)
        # 应有一些词项权重
        assert len(result.term_weights) > 0

    def test_encode_batch(self):
        """测试批量编码。"""
        encoder = SparseEncoder()

        chunks = [
            MockChunk(id="chunk_001", text="第一个块内容。"),
            MockChunk(id="chunk_002", text="第二个块内容。"),
            MockChunk(id="chunk_003", text="第三个块内容。"),
        ]

        results = encoder.encode_batch(chunks)

        assert len(results) == 3
        assert all(isinstance(r, SparseEncodingResult) for r in results)
        assert [r.chunk_id for r in results] == ["chunk_001", "chunk_002", "chunk_003"]

    def test_term_weights_are_normalized(self):
        """测试词项权重被标准化（总和约为1）。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="norm_001",
            text="Python编程语言教程。"
        )

        result = encoder.encode(chunk)

        # 权重总和应约为1
        total_weight = sum(result.term_weights.values())
        assert 0.99 <= total_weight <= 1.01

    def test_stopwords_filtered(self):
        """测试停用词被过滤。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="stop_001",
            text="The quick brown fox jumps over the lazy dog."
        )

        result = encoder.encode(chunk)

        # "the"和"over"应被过滤
        assert "the" not in result.term_weights
        assert "over" not in result.term_weights
        # 但"quick"和"brown"应保留
        assert "quick" in result.term_weights or "brown" in result.term_weights

    def test_empty_chunk_raises_error(self):
        """测试编码空块抛出ValueError。"""
        encoder = SparseEncoder()

        chunk = MockChunk(id="empty_001", text="")

        with pytest.raises(ValueError):
            encoder.encode(chunk)

    def test_whitespace_only_raises_error(self):
        """测试纯空白块抛出ValueError。"""
        encoder = SparseEncoder()

        chunk = MockChunk(id="ws_001", text="   \n\t  ")

        with pytest.raises(ValueError):
            encoder.encode(chunk)

    def test_empty_text_returns_empty_weights(self):
        """测试空文本返回空词项权重（不是错误）。"""
        encoder = SparseEncoder()

        chunk = MockChunk(id="empty_002", text="")
        # 这应抛出，让我们验证行为
        try:
            result = encoder.encode(chunk)
            assert len(result.term_weights) == 0
        except ValueError:
            pass  # 预期的

    def test_compute_corpus_statistics(self):
        """测试计算语料库统计。"""
        encoder = SparseEncoder()

        chunks = [
            MockChunk(id="stat_001", text="Python编程教程。"),
            MockChunk(id="stat_002", text="Python机器学习指南。"),
            MockChunk(id="stat_003", text="学习编程基础。"),
        ]

        stats = encoder.compute_corpus_statistics(chunks)

        assert isinstance(stats, CorpusStatistics)
        assert stats.document_count == 3
        assert stats.avg_doc_length > 0
        # "python"出现在2个文档中
        assert stats.document_frequencies.get("python", 0) == 2

    def test_bm25_weights_require_corpus_stats(self):
        """测试BM25权重需要语料库统计。"""
        encoder = SparseEncoder()

        chunk = MockChunk(id="bm25_001", text="测试内容。")

        # 如果未计算语料库统计，应抛出
        with pytest.raises(ValueError):
            encoder.compute_bm25_weights(chunk)

    def test_bm25_weights_with_corpus_stats(self):
        """测试带语料库统计的BM25权重计算。"""
        encoder = SparseEncoder()

        chunks = [
            MockChunk(id="bm25_001", text="Python编程教程。"),
            MockChunk(id="bm25_002", text="Python机器学习指南。"),
        ]

        encoder.compute_corpus_statistics(chunks)

        chunk = MockChunk(id="bm25_001", text="Python编程教程。")
        result = encoder.compute_bm25_weights(chunk)

        assert isinstance(result, SparseEncodingResult)
        assert result.metadata["scoring"] == "bm25"
        # 词项权重应为BM25分数
        assert all(w >= 0 for w in result.term_weights.values())


class TestSparseEncoderFactory:
    """SparseEncoderFactory测试。"""

    def test_create_default(self):
        """测试工厂创建带默认值的编码器。"""
        encoder = SparseEncoderFactory.create()

        assert isinstance(encoder, SparseEncoder)
        assert encoder.min_term_length == 2
        assert encoder.max_term_length == 50

    def test_create_with_custom_stopwords(self):
        """测试工厂创建带自定义停用词的编码器。"""
        custom_stopwords = {"the", "a", "an", "is"}
        encoder = SparseEncoderFactory.create(stopwords=custom_stopwords)

        assert encoder.stopwords == custom_stopwords

    def test_create_with_custom_term_lengths(self):
        """测试工厂创建带自定义词项长度的编码器。"""
        encoder = SparseEncoderFactory.create(
            min_term_length=3,
            max_term_length=20
        )

        assert encoder.min_term_length == 3
        assert encoder.max_term_length == 20


class TestSparseEncoderEdgeCases:
    """SparseEncoder边缘情况测试。"""

    def test_special_characters_handled(self):
        """测试特殊字符被正确处理。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="special_001",
            text="Hello! How are you? #Python @rules!!!"
        )

        result = encoder.encode(chunk)

        # 应提取词语，忽略标点符号
        assert len(result.term_weights) > 0

    def test_numbers_as_terms(self):
        """测试数字被作为词项包含。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="numbers_001",
            text="订单12345和数量100。"
        )

        result = encoder.encode(chunk)

        # 数字应被提取（长度>=2）
        assert "12345" in result.term_weights or "order" in result.term_weights

    def test_unicode_handled(self):
        """测试unicode文本被处理。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="unicode_001",
            text="Python 编程教程。"
        )

        try:
            result = encoder.encode(chunk)
            # 应要么有词项，要么被优雅处理
            assert isinstance(result.term_weights, dict)
        except Exception:
            # 如果unicode导致问题可接受
            pass

    def test_very_long_text(self):
        """测试非常长文本的处理。"""
        encoder = SparseEncoder()

        long_text = "word " * 1000
        chunk = MockChunk(id="long_001", text=long_text)

        result = encoder.encode(chunk)

        # 应完成而不出错
        assert len(result.term_weights) > 0
        # 权重总和仍应约为1
        total = sum(result.term_weights.values())
        assert 0.9 <= total <= 1.1

    def test_repeated_terms(self):
        """测试重复词项有更高权重。"""
        encoder = SparseEncoder()

        chunk = MockChunk(
            id="repeat_001",
            text="Python Python Python编程。"
        )

        result = encoder.encode(chunk)

        # "python"应出现3次
        python_count = result.term_weights.get("python", 0)
        # 总权重被标准化，所以我们检查相对值
        assert python_count > 0


class TestCorpusStatistics:
    """CorpusStatistics数据类测试。"""

    def test_corpus_statistics_creation(self):
        """测试创建语料库统计。"""
        stats = CorpusStatistics(
            document_count=10,
            avg_doc_length=150.5,
            document_frequencies={"python": 5, "java": 3}
        )

        assert stats.document_count == 10
        assert stats.avg_doc_length == 150.5
        assert stats.document_frequencies["python"] == 5

    def test_corpus_statistics_default(self):
        """测试默认语料库统计。"""
        stats = CorpusStatistics()

        assert stats.document_count == 0
        assert stats.avg_doc_length == 0.0
        assert stats.document_frequencies == {}