"""Evaluator工厂测试。"""

import pytest

from src.core.settings import EvaluationConfig
from src.libs.evaluator.base_evaluator import BaseEvaluator, EvaluationResult, CustomEvaluator
from src.libs.evaluator.evaluator_factory import EvaluatorFactory


class FakeEvaluator(BaseEvaluator):
    """用于测试的假Evaluator实现。"""

    def __init__(self, config: EvaluationConfig | None = None):
        self.config = config
        self.call_count = 0

    def evaluate(
        self,
        query: str,
        retrieved_ids: list[str],
        golden_ids: list[str],
        trace=None,
    ) -> EvaluationResult:
        self.call_count += 1
        self._validate_inputs(query, retrieved_ids, golden_ids)
        return EvaluationResult(
            metrics={"fake_score": 0.95},
            metadata={"query": query},
        )


class TestEvaluatorFactoryCreate:
    """测试 EvaluatorFactory.create() 路由逻辑。"""

    def test_custom_provider_returns_custom_evaluator(self) -> None:
        """提供商'custom'应返回CustomEvaluator。"""
        config = EvaluationConfig(provider="custom")
        evaluator = EvaluatorFactory.create(config)
        assert isinstance(evaluator, CustomEvaluator)

    def test_none_config_returns_custom_evaluator(self) -> None:
        """None配置应返回CustomEvaluator。"""
        evaluator = EvaluatorFactory.create(None)
        assert isinstance(evaluator, CustomEvaluator)

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        config = EvaluationConfig(provider="unknown_provider")
        with pytest.raises(ValueError, match="不支持的 Evaluator 提供商"):
            EvaluatorFactory.create(config)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        config = EvaluationConfig(provider="bad_provider")
        with pytest.raises(ValueError) as exc_info:
            EvaluatorFactory.create(config)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "custom" in error_msg


class TestBaseEvaluatorInterface:
    """测试 BaseEvaluator 抽象接口。"""

    def test_fake_evaluator_responds_to_evaluate(self) -> None:
        """假Evaluator应响应evaluate。"""
        evaluator = FakeEvaluator()

        result = evaluator.evaluate(
            query="什么是AI？",
            retrieved_ids=["id1", "id2", "id3"],
            golden_ids=["id1", "id4"],
        )

        assert isinstance(result, EvaluationResult)
        assert "fake_score" in result.metrics
        assert evaluator.call_count == 1

    def test_base_evaluator_validates_query(self) -> None:
        """BaseEvaluator应验证查询格式。"""
        evaluator = FakeEvaluator()

        with pytest.raises(ValueError, match="必须是字符串"):
            evaluator.evaluate(123, ["id1"], ["id2"])

    def test_base_evaluator_validates_retrieved_ids(self) -> None:
        """BaseEvaluator应验证retrieved_ids格式。"""
        evaluator = FakeEvaluator()

        with pytest.raises(ValueError, match="必须是列表"):
            evaluator.evaluate("query", "不是列表", ["id1"])

    def test_base_evaluator_validates_golden_ids(self) -> None:
        """BaseEvaluator应验证golden_ids格式。"""
        evaluator = FakeEvaluator()

        with pytest.raises(ValueError, match="必须是列表"):
            evaluator.evaluate("query", ["id1"], "不是列表")


class TestCustomEvaluator:
    """测试 CustomEvaluator 指标计算。"""

    def test_hit_rate_when_hit_exists(self) -> None:
        """当至少有一个检索结果在golden中时，命中率应为1.0。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2", "id3"],
            golden_ids=["id3", "id4"],  # id3被检索到
        )

        assert result.metrics["hit_rate"] == 1.0

    def test_hit_rate_when_no_hit(self) -> None:
        """当没有检索结果在golden中时，命中率应为0.0。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2"],
            golden_ids=["id3", "id4"],  # 没有匹配
        )

        assert result.metrics["hit_rate"] == 0.0

    def test_mrr_with_first_hit(self) -> None:
        """当第一个检索结果在golden中时，MRR应为1.0。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2", "id3"],
            golden_ids=["id1", "id4"],  # id1是第一个
        )

        assert result.metrics["mrr"] == 1.0

    def test_mrr_with_second_hit(self) -> None:
        """当第二个检索结果在golden中时，MRR应为0.5。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2", "id3"],
            golden_ids=["id2", "id4"],  # id2是第二个（索引1）
        )

        assert result.metrics["mrr"] == 0.5

    def test_mrr_with_no_hit(self) -> None:
        """当没有检索结果在golden中时，MRR应为0.0。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2"],
            golden_ids=["id3", "id4"],  # 没有匹配
        )

        assert result.metrics["mrr"] == 0.0

    def test_precision_calculation(self) -> None:
        """精确率计算应该正确。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2", "id3", "id4"],
            golden_ids=["id2", "id4"],  # 4个检索中有2个命中
        )

        assert result.metrics["precision"] == 0.5

    def test_empty_retrieved_ids(self) -> None:
        """应该处理空的retrieved_ids。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=[],
            golden_ids=["id1"],
        )

        assert result.metrics["hit_rate"] == 0.0
        assert result.metrics["mrr"] == 0.0
        assert result.metrics["precision"] == 0.0

    def test_empty_golden_ids(self) -> None:
        """应该处理空的golden_ids。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id2"],
            golden_ids=[],
        )

        assert result.metrics["hit_rate"] == 0.0
        assert result.metrics["mrr"] == 0.0
        assert result.metrics["precision"] == 0.0


class TestEvaluatorFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(EvaluatorFactory._PROVIDERS)

        try:
            EvaluatorFactory.register_provider("custom2", "mypackage.custom_evaluator2")
            assert "custom2" in EvaluatorFactory._PROVIDERS
            assert EvaluatorFactory._PROVIDERS["custom2"] == "mypackage.custom_evaluator2"
        finally:
            EvaluatorFactory._PROVIDERS = original_providers


class TestEvaluationResult:
    """测试 EvaluationResult 数据类。"""

    def test_evaluation_result_creation(self) -> None:
        """EvaluationResult应存储指标和元数据。"""
        result = EvaluationResult(
            metrics={"accuracy": 0.9, "f1": 0.85},
            metadata={"model": "test"},
        )
        assert result.metrics["accuracy"] == 0.9
        assert result.metadata["model"] == "test"

    def test_evaluation_result_defaults(self) -> None:
        """EvaluationResult可选字段应正确默认值。"""
        result = EvaluationResult(metrics={"score": 1.0})
        assert result.metadata is None


class TestEvaluatorIntegration:
    """Evaluator功能集成测试。"""

    def test_evaluator_handles_duplicates(self) -> None:
        """Evaluator应处理检索列表中的重复ID。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test",
            retrieved_ids=["id1", "id1", "id2"],  # id1出现两次
            golden_ids=["id1"],
        )

        # 仍然应该检测到命中
        assert result.metrics["hit_rate"] == 1.0

    def test_evaluator_metadata_contains_counts(self) -> None:
        """Evaluator元数据应包含计数。"""
        evaluator = CustomEvaluator()

        result = evaluator.evaluate(
            query="test query",
            retrieved_ids=["id1", "id2"],
            golden_ids=["id1", "id3", "id4"],
        )

        assert result.metadata["query"] == "test query"
        assert result.metadata["retrieved_count"] == 2
        assert result.metadata["golden_count"] == 3