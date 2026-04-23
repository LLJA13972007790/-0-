"""Modular RAG MCP Server 的基础 VectorStore 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class VectorRecord:
    """用于向量存储的单条记录。"""

    id: str
    vector: list[float]
    text: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class QueryResult:
    """向量查询的结果。"""

    records: list[VectorRecord]
    scores: list[float] | None = None


class BaseVectorStore(ABC):
    """向量存储提供者的抽象基类。

    所有向量存储实现必须继承自此类并实现 upsert() 和 query() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的向量存储。
    """

    @abstractmethod
    def upsert(
        self,
        records: list[VectorRecord],
        trace: Any | None = None,
    ) -> None:
        """在向量存储中插入或更新记录。

        Args:
            records: 要 upsert 的 VectorRecord 列表。
            trace: 可选的追踪上下文，用于可观测性。

        Raises:
            ValueError: 如果记录格式无效。
            RuntimeError: 如果 upsert 操作失败。
        """
        ...

    @abstractmethod
    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> QueryResult:
        """查询向量存储以获取相似记录。

        Args:
            vector: 要搜索的查询向量。
            top_k: 返回的结果数量。
            filters: 可选的元数据过滤器。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含匹配记录和分数的 QueryResult。

        Raises:
            ValueError: 如果查询格式无效。
            RuntimeError: 如果查询操作失败。
        """
        ...

    def _validate_vector(self, vector: list[float]) -> None:
        """验证向量。

        Args:
            vector: 要验证的向量。

        Raises:
            ValueError: 如果向量无效。
        """
        if not isinstance(vector, list):
            raise ValueError(
                f"vector 必须是列表, 收到 {type(vector).__name__}"
            )
        if not vector:
            raise ValueError("vector 不能为空")
        for i, v in enumerate(vector):
            if not isinstance(v, (int, float)):
                raise ValueError(
                    f"vector[{i}] 必须是数字, 收到 {type(v).__name__}"
                )

    def _validate_records(self, records: list[VectorRecord]) -> None:
        """验证记录列表。

        Args:
            records: 要验证的 VectorRecord 列表。

        Raises:
            ValueError: 如果记录无效。
        """
        if not isinstance(records, list):
            raise ValueError(
                f"records 必须是列表, 收到 {type(records).__name__}"
            )
        for i, record in enumerate(records):
            if not isinstance(record, VectorRecord):
                raise ValueError(
                    f"records[{i}] 必须是 VectorRecord, 收到 {type(record).__name__}"
                )