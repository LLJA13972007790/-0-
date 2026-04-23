"""使用模拟评分器的Cross-Encoder Reranker单元测试。

测试Cross-Encoder Reranker正确处理带模拟评分的重排序。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock

from src.core.settings import RerankConfig
from src.libs.reranker.base_reranker import RerankResult
from src.libs.reranker.cross_encoder_reranker import CrossEncoderReranker, create_reranker
from src.libs.reranker.reranker_factory import RerankerFactory


@pytest.fixture
def reranker():
    """创建CrossEncoderReranker实例。"""
    config = RerankConfig(provider="cross-encoder", model="cross-encoder-model")
    return CrossEncoderReranker(config)


@pytest.fixture
def reranker_no_texts():
    """创建没有候选文本的CrossEncoderReranker。"""
    config = RerankConfig(provider="cross-encoder", model="cross-encoder-model")
    return CrossEncoderReranker(config)


class TestCrossEncoderReranker:
    """Cross-Encoder Reranker实现测试。"""

    def test_rerank_validates_inputs(self, reranker):
        """rerank()应验证输入格式。"""
        # 空查询应抛出
        with pytest.raises(ValueError, match="不能为空"):
            reranker.rerank(query="", candidate_ids=["doc1", "doc2"])

        # 非列表candidate_ids应抛出
        with pytest.raises(ValueError, match="必须是列表"):
            reranker.rerank(query="test", candidate_ids="不是列表")

    def test_rerank_with_no_candidates(self, reranker):
        """rerank()应处理空候选列表。"""
        result = reranker.rerank(query="test query", candidate_ids=[])

        assert isinstance(result, RerankResult)
        assert result.reranked_ids == []

    def test_rerank_returns_original_order_without_texts(self, reranker_no_texts):
        """没有candidate_texts时rerank()应返回原始顺序和统一分数。"""
        candidate_ids = ["doc1", "doc2", "doc3"]

        result = reranker_no_texts.rerank(
            query="test query",
            candidate_ids=candidate_ids,
            candidate_texts=None,
        )

        # 当没有提供文本时，应返回原始顺序
        assert result.reranked_ids == candidate_ids
        assert result.scores == [1.0, 1.0, 1.0]
        assert result.metadata["reranked"] is False

    def test_rerank_with_candidate_texts_returns_scores(self, reranker):
        """有candidate_texts时rerank()应返回分数和重排序顺序。"""
        candidate_ids = ["doc1", "doc2", "doc3"]
        candidate_texts = ["文本1", "文本2", "文本3"]

        # 模拟_get_model返回模拟评分器
        mock_model = MagicMock()
        mock_model.score.return_value = 0.5

        with patch.object(reranker, "_get_model", return_value=mock_model):
            result = reranker.rerank(
                query="test query",
                candidate_ids=candidate_ids,
                candidate_texts=candidate_texts,
            )

        # 应返回结果
        assert isinstance(result, RerankResult)
        assert len(result.reranked_ids) == 3
        assert len(result.scores) == 3

    def test_rerank_model_not_implemented_error(self, reranker):
        """如果模型未加载，rerank()应抛出NotImplementedError。"""
        # 将模型设置为None以触发NotImplementedError
        reranker._model = None

        # _get_model方法抛出NotImplementedError
        with pytest.raises(NotImplementedError):
            reranker._get_model()

    def test_rerank_returns_placeholder_scores(self, reranker):
        """rerank()当前返回占位符统一分数。

        注意：实际实现是一个占位符，根据位置返回统一分数，
        而不是实际的cross-encoder评分。此测试记录当前行为。
        """
        candidate_ids = ["doc1", "doc2", "doc3"]
        candidate_texts = ["文本1", "文本2", "文本3"]

        # 模拟_get_model - 但当前实现不使用它
        mock_model = MagicMock()
        mock_model.score.return_value = 0.5

        with patch.object(reranker, "_get_model", return_value=mock_model):
            result = reranker.rerank(
                query="test query",
                candidate_ids=candidate_ids,
                candidate_texts=candidate_texts,
            )

        # 当前占位符实现根据位置返回统一下降分数
        assert result.reranked_ids == candidate_ids
        # 占位符分数: 1/1, 1/2, 1/3
        assert result.scores[0] == 1.0
        assert result.scores[1] == 0.5
        assert result.scores[2] == pytest.approx(0.333, rel=0.01)

    def test_rerank_metadata_contains_info(self, reranker):
        """rerank()元数据应包含reranker信息。"""
        candidate_ids = ["doc1", "doc2"]
        candidate_texts = ["文本1", "文本2"]

        mock_model = MagicMock()
        mock_model.score.side_effect = [0.5, 0.5]

        with patch.object(reranker, "_get_model", return_value=mock_model):
            result = reranker.rerank(
                query="test query",
                candidate_ids=candidate_ids,
                candidate_texts=candidate_texts,
            )

        assert result.metadata["reranker"] == "cross-encoder"
        assert result.metadata["reranked"] is True
        assert result.metadata["model"] == "cross-encoder-model"


class TestCrossEncoderRerankerFactory:
    """测试Cross-Encoder的RerankerFactory路由。"""

    def test_factory_routes_to_cross_encoder(self):
        """当提供商是'cross-encoder'时，工厂应路由到Cross-Encoder。"""
        config = RerankConfig(provider="cross-encoder", model="cross-encoder-model")

        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_reranker.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = RerankerFactory.create(config)

            mock_module.create_reranker.assert_called_once_with(config)

    def test_factory_raises_for_unknown_provider(self):
        """对于未知提供商，工厂应抛出ValueError。"""
        config = RerankConfig(provider="unknown", model="test")

        with pytest.raises(ValueError) as exc_info:
            RerankerFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()


class TestCreateCrossEncoderReranker:
    """测试create_reranker工厂函数。"""

    def test_create_cross_encoder_reranker(self):
        """create_reranker应创建CrossEncoderReranker实例。"""
        config = RerankConfig(provider="cross-encoder", model="cross-encoder-model")
        reranker = create_reranker(config)
        assert isinstance(reranker, CrossEncoderReranker)


class TestCrossEncoderRerankerOutput:
    """测试Cross-Encoder Reranker输出结构。"""

    def test_rerank_returns_structured_output(self, reranker):
        """rerank()应返回结构化的RerankResult。"""
        mock_model = MagicMock()
        mock_model.score.side_effect = [0.5, 0.5]

        with patch.object(reranker, "_get_model", return_value=mock_model):
            result = reranker.rerank(
                query="test",
                candidate_ids=["doc1", "doc2"],
                candidate_texts=["文本1", "文本2"],
            )

        # 应有reranked_ids
        assert isinstance(result.reranked_ids, list)
        # 应有分数
        assert isinstance(result.scores, list)
        # 应有元数据
        assert isinstance(result.metadata, dict)

    def test_rerank_scores_are_valid(self, reranker):
        """rerank()应返回0到1之间的有效分数。"""
        mock_model = MagicMock()
        mock_model.score.side_effect = [0.3, 0.7]

        with patch.object(reranker, "_get_model", return_value=mock_model):
            result = reranker.rerank(
                query="test",
                candidate_ids=["doc1", "doc2"],
                candidate_texts=["文本1", "文本2"],
            )

        # 所有分数应在0到1之间
        for score in result.scores:
            assert 0.0 <= score <= 1.0


class TestCrossEncoderRerankerFallback:
    """测试Cross-Encoder Reranker的回退行为。"""

    def test_rerank_without_texts_provides_fallback_signal(self, reranker):
        """没有candidate_texts时rerank()应提供回退信号。"""
        result = reranker.rerank(
            query="test",
            candidate_ids=["doc1", "doc2", "doc3"],
            candidate_texts=None,
        )

        # 应返回原始顺序
        assert result.reranked_ids == ["doc1", "doc2", "doc3"]
        # 应指示未重排序
        assert result.metadata["reranked"] is False

    def test_rerank_preserves_all_candidates(self, reranker):
        """即使使用回退，rerank()也应保留所有候选。"""
        result = reranker.rerank(
            query="test",
            candidate_ids=["doc1", "doc2", "doc3"],
            candidate_texts=None,
        )

        # 所有候选应被保留
        assert len(result.reranked_ids) == 3
        assert set(result.reranked_ids) == {"doc1", "doc2", "doc3"}