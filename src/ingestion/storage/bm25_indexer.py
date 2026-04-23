"""用于构建和查询 BM25 索引的 BM25 索引器。

此模块实现 BM25 索引存储和检索，
将索引持久化到磁盘以供以后使用。
"""

import os
import json
import math
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple
from collections import Counter
import logging


logger = logging.getLogger(__name__)


# 默认存储目录
DEFAULT_BM25_DIR = "data/db/bm25"


@dataclass
class BM25Document:
    """BM25 索引中的文档。

    Attributes:
        chunk_id: 唯一文档/块 ID。
        terms: 文档中的词列表。
        term_freqs: 词频字典。
    """

    chunk_id: str
    terms: List[str]
    term_freqs: Dict[str, int]


@dataclass
class BM25Index:
    """BM25 索引数据结构。

    Attributes:
        documents: chunk_id 到 BM25Document 的映射。
        document_count: 文档总数。
        avg_doc_length: 平均文档长度。
        document_frequencies: 每个词的文档频率。
    """

    documents: Dict[str, BM25Document] = field(default_factory=dict)
    document_count: int = 0
    avg_doc_length: float = 0.0
    document_frequencies: Dict[str, int] = field(default_factory=dict)


class BM25Indexer:
    """用于构建和查询 BM25 索引的索引器。

    此索引器从块构建 BM25 索引并将其
    持久化到磁盘以供以后检索。

    Attributes:
        storage_dir: 索引存储目录。
        k1: BM25 k1 参数（词频饱和度）。
        b: BM25 b 参数（长度归一化）。
    """

    def __init__(
        self,
        storage_dir: str = DEFAULT_BM25_DIR,
        k1: float = 1.5,
        b: float = 0.75
    ):
        """初始化 BM25Indexer。

        Args:
            storage_dir: 索引存储目录。
            k1: BM25 k1 参数。
            b: BM25 b 参数。
        """
        self.storage_dir = storage_dir
        self.k1 = k1
        self.b = b
        self._index = BM25Index()

    def build(
        self,
        chunk_ids: List[str],
        term_weights: List[Dict[str, float]]
    ) -> None:
        """从块构建 BM25 索引。

        Args:
            chunk_ids: 块 ID 列表。
            term_weights: 词权重字典列表（来自 SparseEncoder）。
        """
        if len(chunk_ids) != len(term_weights):
            raise ValueError("chunk_ids 和 term_weights 必须具有相同长度")

        # 清除现有索引
        self._index = BM25Index()
        total_length = 0

        for chunk_id, weights in zip(chunk_ids, term_weights):
            # 从权重中提取词（非零权重的词）
            terms = [term for term, weight in weights.items() if weight > 0]
            term_freqs = {term: int(freq * 1000) for term, freq in weights.items() if freq > 0}

            doc = BM25Document(
                chunk_id=chunk_id,
                terms=terms,
                term_freqs=term_freqs
            )

            self._index.documents[chunk_id] = doc
            total_length += len(terms)

            # 更新文档频率
            for term in set(terms):
                self._index.document_frequencies[term] = \
                    self._index.document_frequencies.get(term, 0) + 1

        self._index.document_count = len(chunk_ids)
        self._index.avg_doc_length = total_length / len(chunk_ids) if chunk_ids else 0

        logger.info(f"构建了包含 {self._index.document_count} 个文档的 BM25 索引")

    def query(self, query_terms: List[str], top_k: int = 10) -> List[Tuple[str, float]]:
        """查询 BM25 索引。

        Args:
            query_terms: 查询词列表。
            top_k: 返回的顶部结果数量。

        Returns:
            按分数降序排序的 (chunk_id, score) 元组列表。
        """
        if self._index.document_count == 0:
            return []

        scores: Dict[str, float] = {}

        for term in query_terms:
            if term not in self._index.document_frequencies:
                continue

            # 计算 IDF
            df = self._index.document_frequencies[term]
            idf = math.log(
                (self._index.document_count - df + 0.5) /
                (df + 0.5) + 1
            )

            # 为包含此词的每个文档添加 BM25 分数
            for chunk_id, doc in self._index.documents.items():
                if term in doc.term_freqs:
                    tf = doc.term_freqs[term] / 1000  # 取消缩放
                    doc_len = len(doc.terms)

                    # BM25 评分
                    score = idf * (tf * (self.k1 + 1)) / (
                        tf + self.k1 * (1 - self.b + self.b * doc_len / self._index.avg_doc_length)
                    )

                    scores[chunk_id] = scores.get(chunk_id, 0) + score

        # 按分数降序排序
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_results[:top_k]

    def save(self, collection: str) -> str:
        """将索引保存到磁盘。

        Args:
            collection: 索引的集合名称。

        Returns:
            保存的索引文件的路径。
        """
        # 创建目录（如果需要）
        collection_dir = os.path.join(self.storage_dir, collection)
        os.makedirs(collection_dir, exist_ok=True)

        index_path = os.path.join(collection_dir, "bm25_index.json")

        # 序列化索引数据
        data = {
            "document_count": self._index.document_count,
            "avg_doc_length": self._index.avg_doc_length,
            "document_frequencies": self._index.document_frequencies,
            "documents": {
                chunk_id: {
                    "chunk_id": doc.chunk_id,
                    "terms": doc.terms,
                    "term_freqs": doc.term_freqs
                }
                for chunk_id, doc in self._index.documents.items()
            }
        }

        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"将 BM25 索引保存到 {index_path}")
        return index_path

    def load(self, collection: str) -> bool:
        """从磁盘加载索引。

        Args:
            collection: 要加载的集合名称。

        Returns:
            如果加载成功则返回 True，否则返回 False。
        """
        index_path = os.path.join(self.storage_dir, collection, "bm25_index.json")

        if not os.path.exists(index_path):
            logger.warning(f"未找到 BM25 索引: {index_path}")
            return False

        try:
            with open(index_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 重建索引
            self._index = BM25Index()
            self._index.document_count = data["document_count"]
            self._index.avg_doc_length = data["avg_doc_length"]
            self._index.document_frequencies = data["document_frequencies"]
            self._index.documents = {
                chunk_id: BM25Document(
                    chunk_id=doc["chunk_id"],
                    terms=doc["terms"],
                    term_freqs=doc["term_freqs"]
                )
                for chunk_id, doc in data["documents"].items()
            }

            logger.info(f"加载了包含 {self._index.document_count} 个文档的 BM25 索引")
            return True

        except Exception as e:
            logger.error(f"加载 BM25 索引失败: {e}")
            return False

    def clear(self) -> None:
        """清除内存中的索引。"""
        self._index = BM25Index()

    def get_stats(self) -> Dict[str, any]:
        """获取索引统计信息。

        Returns:
            包含索引统计信息的字典。
        """
        return {
            "document_count": self._index.document_count,
            "avg_doc_length": self._index.avg_doc_length,
            "unique_terms": len(self._index.document_frequencies),
            "storage_dir": self.storage_dir
        }


class BM25IndexerFactory:
    """用于创建 BM25Indexer 实例的工厂类。"""

    @staticmethod
    def create(
        storage_dir: str = DEFAULT_BM25_DIR,
        k1: float = 1.5,
        b: float = 0.75
    ) -> BM25Indexer:
        """创建 BM25Indexer 实例。

        Args:
            storage_dir: 索引存储目录。
            k1: BM25 k1 参数。
            b: BM25 b 参数。

        Returns:
            配置好的 BM25Indexer 实例。
        """
        return BM25Indexer(storage_dir=storage_dir, k1=k1, b=b)