"""Reranker工厂测试。"""

import pytest
from unittest.mock import patch

from src.core.settings import RerankConfig
from src.libs.reranker.base_reranker import BaseReranker, RerankResult, NoneReranker
from src.libs.reranker.reranker_factory import RerankerFactory


class FakeReranker(BaseReranker):
    """用于测试的假Reranker实现。"""

    def __init__(self, config: RerankConfig | None = None):
        self.config = config
        self.call_count = 0

    def rerank(
        self,
        query: str,
        candidate_ids: list[str],
        candidate_texts: list[str] | None = None,
        trace=None,
    ) -> RerankResult:
        self.call_count += 1
        self._validate_inputs(query, candidate_ids, candidate_texts)
        # 简单反转顺序用于测试
        return RerankResult(
            reranked_ids=list(reversed(candidate_ids)),
            scores=[0.9] * len(candidate_ids),
            metadata={"reranker": "fake"},
        )


class TestRerankerFactoryCreate:
    """测试 RerankerFactory.create() 路由逻辑。"""

    def test_none_provider_returns_none_reranker(self) -> None:
        """提供商'none'应返回NoneReranker。"""
        config = RerankConfig(provider="none")
        reranker = RerankerFactory.create(config)
        assert isinstance(reranker, NoneReranker)

    def test_none_config_returns_none_reranker(self) -> None:
        """None配置应返回NoneReranker。"""
        reranker = RerankerFactory.create(None)
        assert isinstance(reranker, NoneReranker)

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        config = RerankConfig(provider="unknown_provider")
        with pytest.raises(ValueError, match="不支持的 Reranker 提供商"):
            RerankerFactory.create(config)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        config = RerankConfig(provider="bad_provider")
        with pytest.raises(ValueError) as exc_info:
            RerankerFactory.create(config)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "cross-encoder" in error_msg

    def test_factory_routes_by_provider(self) -> None:
        """工厂应根据提供商路由到正确的实现。"""
        original_providers = dict(RerankerFactory._PROVIDERS)

        try:
            def fake_create(config=None) -> BaseReranker:
                return FakeReranker(config)

            RerankerFactory._PROVIDERS = {
                "none": None,
                "fake": "fake_module",
            }

            with patch(
                "importlib.import_module",
                return_value=type("MockModule", (), {"create_reranker": fake_create}),
            ):
                config = RerankConfig(provider="fake")
                reranker = RerankerFactory.create(config)
                assert isinstance(reranker, FakeReranker)
        finally:
            RerankerFactory._PROVIDERS = original_providers


class TestBaseRerankerInterface:
    """测试 BaseReranker 抽象接口。"""

    def test_fake_reranker_responds_to_rerank(self) -> None:
        """假Reranker应响应rerank。"""
        reranker = FakeReranker()

        query = "什么是AI？"
        candidate_ids = ["id1", "id2", "id3"]
        candidate_texts = ["文本1", "文本2", "文本3"]

        result = reranker.rerank(query, candidate_ids, candidate_texts)

        assert isinstance(result, RerankResult)
        assert result.reranked_ids == ["id3", "id2", "id1"]  # 反转
        assert len(result.scores) == 3
        assert reranker.call_count == 1

    def test_base_reranker_validates_query(self) -> None:
        """BaseReranker应验证查询格式。"""
        reranker = FakeReranker()

        with pytest.raises(ValueError, match="必须是字符串"):
            reranker.rerank(123, ["id1"])

        with pytest.raises(ValueError, match="不能为空"):
            reranker.rerank("", ["id1"])

    def test_base_reranker_validates_candidate_ids(self) -> None:
        """BaseReranker应验证candidate_ids格式。"""
        reranker = FakeReranker()

        with pytest.raises(ValueError, match="必须是列表"):
            reranker.rerank("query", "不是列表")

    def test_base_reranker_validates_candidate_texts_length(self) -> None:
        """BaseReranker应验证candidate_texts长度匹配。"""
        reranker = FakeReranker()

        with pytest.raises(
            ValueError, match="必须与 candidate_ids 长度匹配"
        ):
            reranker.rerank(
                "query",
                ["id1", "id2"],
                ["只有一个文本"],  # 不匹配
            )


class TestNoneReranker:
    """测试 NoneReranker（默认回退）。"""

    def test_none_reranker_preserves_order(self) -> None:
        """NoneReranker应按原始顺序返回候选。"""
        reranker = NoneReranker()

        query = "忽略的查询"
        candidate_ids = ["id1", "id2", "id3"]

        result = reranker.rerank(query, candidate_ids)

        assert result.reranked_ids == ["id1", "id2", "id3"]
        assert result.scores is None
        assert result.metadata["reranker"] == "none"

    def test_none_reranker_ignores_texts(self) -> None:
        """NoneReranker应忽略candidate_texts参数。"""
        reranker = NoneReranker()

        result = reranker.rerank(
            query="query",
            candidate_ids=["id1", "id2"],
            candidate_texts=["text1", "text2", "text3"],  # 会被忽略
        )

        assert result.reranked_ids == ["id1", "id2"]


class TestRerankerFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(RerankerFactory._PROVIDERS)

        try:
            RerankerFactory.register_provider("custom", "mypackage.custom_reranker")
            assert "custom" in RerankerFactory._PROVIDERS
            assert RerankerFactory._PROVIDERS["custom"] == "mypackage.custom_reranker"
        finally:
            RerankerFactory._PROVIDERS = original_providers


class TestRerankResult:
    """测试 RerankResult 数据类。"""

    def test_rerank_result_creation(self) -> None:
        """RerankResult应存储重排序后的ID和分数。"""
        result = RerankResult(
            reranked_ids=["id3", "id1", "id2"],
            scores=[0.9, 0.8, 0.7],
            metadata={"reranker": "test"},
        )
        assert result.reranked_ids == ["id3", "id1", "id2"]
        assert result.scores == [0.9, 0.8, 0.7]
        assert result.metadata["reranker"] == "test"

    def test_rerank_result_defaults(self) -> None:
        """RerankResult可选字段应正确默认值。"""
        result = RerankResult(reranked_ids=["id1"])
        assert result.scores is None
        assert result.metadata is None


class TestRerankerIntegration:
    """Reranker功能集成测试。"""

    def test_reranker_handles_empty_candidates(self) -> None:
        """Reranker应处理空候选列表。"""
        reranker = FakeReranker()

        result = reranker.rerank(query="test", candidate_ids=[])

        assert result.reranked_ids == []

    def test_reranker_preserves_scores_order(self) -> None:
        """Reranker应返回与重排序ID对齐的分数。"""
        reranker = FakeReranker()

        result = reranker.rerank(
            query="test",
            candidate_ids=["id1", "id2"],
            candidate_texts=["text1", "text2"],
        )

        assert len(result.reranked_ids) == len(result.scores)