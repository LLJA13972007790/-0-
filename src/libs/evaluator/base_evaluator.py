"""Modular RAG MCP Server 的基础 Evaluator 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class EvaluationResult:
    """评估操作的结果。"""

    metrics: dict[str, float]
    metadata: dict[str, Any] | None = None


class BaseEvaluator(ABC):
    """评估的抽象基类。

    所有评估器实现必须继承自此类并实现 evaluate() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的评估策略。
    """

    @abstractmethod
    def evaluate(
        self,
        query: str,
        retrieved_ids: list[str],
        golden_ids: list[str],
        trace: Any | None = None,
    ) -> EvaluationResult:
        """根据标准集评估检索结果。

        Args:
            query: 原始查询字符串。
            retrieved_ids: 检索到的文档 ID 列表。
            golden_ids: 标准（正确）文档 ID 列表。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含指标和可选元数据的 EvaluationResult。

        Raises:
            ValueError: 如果输入格式无效。
            RuntimeError: 如果评估操作失败。
        """
        ...

    def _validate_inputs(
        self, query: str, retrieved_ids: list[str], golden_ids: list[str]
    ) -> None:
        """验证评估输入。

        Args:
            query: 要验证的查询字符串。
            retrieved_ids: 检索到的 ID 列表。
            golden_ids: 标准 ID 列表。

        Raises:
            ValueError: 如果输入无效。
        """
        if not isinstance(query, str):
            raise ValueError(
                f"query 必须是字符串, 收到 {type(query).__name__}"
            )
        if not isinstance(retrieved_ids, list):
            raise ValueError(
                f"retrieved_ids 必须是列表, 收到 {type(retrieved_ids).__name__}"
            )
        if not isinstance(golden_ids, list):
            raise ValueError(
                f"golden_ids 必须是列表, 收到 {type(golden_ids).__name__}"
            )


class CustomEvaluator(BaseEvaluator):
    """用于 RAG 指标的自定义轻量级评估器。

    计算常见指标，如 hit_rate 和 mrr（平均倒数排名）。
    """

    def evaluate(
        self,
        query: str,
        retrieved_ids: list[str],
        golden_ids: list[str],
        trace: Any | None = None,
    ) -> EvaluationResult:
        """使用自定义指标评估检索。

        Args:
            query: 原始查询。
            retrieved_ids: 检索到的文档 ID。
            golden_ids: 标准（正确）文档 ID。
            trace: 可选的追踪上下文。

        Returns:
            包含 hit_rate 和 mrr 指标的 EvaluationResult。
        """
        self._validate_inputs(query, retrieved_ids, golden_ids)

        if not retrieved_ids or not golden_ids:
            return EvaluationResult(
                metrics={"hit_rate": 0.0, "mrr": 0.0, "precision": 0.0},
                metadata={"query": query, "retrieved_count": 0, "golden_count": 0},
            )

        # Hit@k: 至少有一个检索到的文档在标准集中
        hit = any(doc_id in golden_ids for doc_id in retrieved_ids)

        # MRR: 首次命中的倒数排名
        mrr = 0.0
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in golden_ids:
                mrr = 1.0 / (i + 1)
                break

        # Precision: |检索到 ∩ 标准| / |检索到|
        hits = sum(1 for doc_id in retrieved_ids if doc_id in golden_ids)
        precision = hits / len(retrieved_ids) if retrieved_ids else 0.0

        return EvaluationResult(
            metrics={
                "hit_rate": 1.0 if hit else 0.0,
                "mrr": mrr,
                "precision": precision,
            },
            metadata={
                "query": query,
                "retrieved_count": len(retrieved_ids),
                "golden_count": len(golden_ids),
            },
        )