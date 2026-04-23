"""Modular RAG MCP Server 的基础 Reranker 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class RerankResult:
    """重排序操作的结果。"""

    reranked_ids: list[str]
    scores: list[float] | None = None
    metadata: dict[str, Any] | None = None


class BaseReranker(ABC):
    """重排序的抽象基类。

    所有重排序器实现必须继承自此类并实现 rerank() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的重排序策略。
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidate_ids: list[str],
        candidate_texts: list[str] | None = None,
        trace: Any | None = None,
    ) -> RerankResult:
        """根据查询对候选文档进行重排序。

        Args:
            query: 搜索查询字符串。
            candidate_ids: 候选文档 ID 列表。
            candidate_texts: 可选的候选文档文本列表。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含重排序 ID 和可选分数的 RerankResult。

        Raises:
            ValueError: 如果输入格式无效。
            RuntimeError: 如果重排序操作失败。
        """
        ...

    def _validate_inputs(
        self, query: str, candidate_ids: list[str], candidate_texts: list[str] | None
    ) -> None:
        """验证重排序器输入。

        Args:
            query: 要验证的查询字符串。
            candidate_ids: 候选 ID 列表。
            candidate_texts: 可选的候选文本列表。

        Raises:
            ValueError: 如果输入无效。
        """
        if not isinstance(query, str):
            raise ValueError(
                f"query 必须是字符串, 收到 {type(query).__name__}"
            )
        if not query:
            raise ValueError("query 不能为空")

        if not isinstance(candidate_ids, list):
            raise ValueError(
                f"candidate_ids 必须是列表, 收到 {type(candidate_ids).__name__}"
            )

        if candidate_texts is not None:
            if not isinstance(candidate_texts, list):
                raise ValueError(
                    f"candidate_texts 必须是列表, 收到 {type(candidate_texts).__name__}"
                )
            if len(candidate_texts) != len(candidate_ids):
                raise ValueError(
                    f"candidate_texts 长度 ({len(candidate_texts)}) 必须匹配 "
                    f"candidate_ids 长度 ({len(candidate_ids)})"
                )


class NoneReranker(BaseReranker):
    """按原始顺序返回候选文档而不进行更改的重排序器。

    这是禁用或不可用重排序时的默认回退。
    """

    def rerank(
        self,
        query: str,
        candidate_ids: list[str],
        candidate_texts: list[str] | None = None,
        trace: Any | None = None,
    ) -> RerankResult:
        """按原始顺序返回候选文档。

        Args:
            query: 被忽略。
            candidate_ids: 原始候选 ID。
            candidate_texts: 被忽略。
            trace: 被忽略。

        Returns:
            包含原始顺序但无分数的 RerankResult。
        """
        return RerankResult(
            reranked_ids=candidate_ids,
            scores=None,
            metadata={"reranker": "none", "original_count": len(candidate_ids)},
        )