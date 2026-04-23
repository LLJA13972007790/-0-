"""幂等向量存储的向量 upsert。

此模块实现向量存储的幂等 upsert 操作，
基于内容哈希生成稳定的块 ID。
"""

import hashlib
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import logging


logger = logging.getLogger(__name__)


@dataclass
class UpsertRecord:
    """要 upsert 的记录。

    Attributes:
        chunk_id: 块的稳定 ID。
        text: 原始文本内容。
        dense_vector: 密集 embedding 向量。
        sparse_vector: 稀疏 BM25 向量。
        metadata: 附加元数据。
    """

    chunk_id: str
    text: str
    dense_vector: Optional[List[float]] = None
    sparse_vector: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = None


@dataclass
class UpsertResult:
    """upsert 操作的结果。

    Attributes:
        chunk_id: upsert 的 ID。
        success: upsert 是否成功。
        updated: 这是更新（vs 新插入）还是新插入。
    """

    chunk_id: str
    success: bool
    updated: bool = False


class VectorUpserter:
    """幂等向量 upsert 操作。

    此类基于内容哈希生成稳定的块 ID，
    并为向量存储提供 upsert 功能。

    Attributes:
        collection: 用于存储的集合名称。
    """

    def __init__(self, collection: str = "default"):
        """初始化 VectorUpserter。

        Args:
            collection: 用于组织向量的集合名称。
        """
        self.collection = collection
        self._storage: Dict[str, UpsertRecord] = {}

    def generate_chunk_id(
        self,
        source_path: str,
        section_path: str,
        content: str
    ) -> str:
        """基于内容哈希生成稳定的块 ID。

        ID 由以下内容生成：hash(source_path + section_path + content_hash)

        Args:
            source_path: 源文档的路径。
            section_path: 文档中的路径/标识符。
            content: 实际的块内容。

        Returns:
            稳定的块 ID 字符串。
        """
        # 组合源和节路径
        path_component = f"{source_path}:{section_path}"

        # 计算内容哈希
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

        # 再次组合和哈希以获得最终 ID
        id_input = f"{path_component}:{content_hash}"
        final_hash = hashlib.sha256(id_input.encode()).hexdigest()[:32]

        return f"chunk_{final_hash}"

    def upsert(
        self,
        chunk_id: str,
        text: str,
        dense_vector: Optional[List[float]] = None,
        sparse_vector: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> UpsertResult:
        """将块 upsert 到存储中。

        Args:
            chunk_id: 稳定的块 ID。
            text: 块文本内容。
            dense_vector: 可选的密集 embedding 向量。
            sparse_vector: 可选的稀疏 BM25 向量。
            metadata: 可选的附加元数据。

        Returns:
            指示成功以及是否为更新的 UpsertResult。
        """
        try:
            existing = chunk_id in self._storage
            old_record = self._storage.get(chunk_id)

            # 创建记录
            record = UpsertRecord(
                chunk_id=chunk_id,
                text=text,
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                metadata=metadata or {}
            )

            # 存储
            self._storage[chunk_id] = record

            logger.debug(f"Upserted chunk {chunk_id}, updated={existing}")

            return UpsertResult(
                chunk_id=chunk_id,
                success=True,
                updated=existing
            )

        except Exception as e:
            logger.error(f"Upsert 失败 for {chunk_id}: {e}")
            return UpsertResult(chunk_id=chunk_id, success=False)

    def upsert_batch(self, records: List[UpsertRecord]) -> List[UpsertResult]:
        """批量 upsert 多个记录。

        Args:
            records: 要 upsert 的 UpsertRecord 列表。

        Returns:
            每个记录的 UpsertResult 列表。
        """
        results = []
        for record in records:
            result = self.upsert(
                chunk_id=record.chunk_id,
                text=record.text,
                dense_vector=record.dense_vector,
                sparse_vector=record.sparse_vector,
                metadata=record.metadata
            )
            results.append(result)
        return results

    def get(self, chunk_id: str) -> Optional[UpsertRecord]:
        """通过 ID 检索块。

        Args:
            chunk_id: 要检索的块的 ID。

        Returns:
            如果找到则返回 UpsertRecord，否则返回 None。
        """
        return self._storage.get(chunk_id)

    def delete(self, chunk_id: str) -> bool:
        """从存储中删除块。

        Args:
            chunk_id: 要删除的块的 ID。

        Returns:
            如果删除则返回 True，如果未找到则返回 False。
        """
        if chunk_id in self._storage:
            del self._storage[chunk_id]
            return True
        return False

    def exists(self, chunk_id: str) -> bool:
        """检查块是否存在。

        Args:
            chunk_id: 要检查的 ID。

        Returns:
            如果存在则返回 True，否则返回 False。
        """
        return chunk_id in self._storage

    def get_all_ids(self) -> List[str]:
        """获取所有存储的块 ID。

        Returns:
            所有块 ID 的列表。
        """
        return list(self._storage.keys())

    def clear(self) -> None:
        """清除所有存储的记录。"""
        self._storage.clear()


class VectorUpserterFactory:
    """用于创建 VectorUpserter 实例的工厂类。"""

    @staticmethod
    def create(collection: str = "default") -> VectorUpserter:
        """创建 VectorUpserter 实例。

        Args:
            collection: 集合名称。

        Returns:
            配置好的 VectorUpserter 实例。
        """
        return VectorUpserter(collection=collection)