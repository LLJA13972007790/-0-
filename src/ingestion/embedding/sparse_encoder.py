"""用于从块生成稀疏向量（BM25 权重）的稀疏编码器。

此模块实现将块编码为适合 BM25 风格关键词搜索的稀疏词权重向量。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Any
import math
import re
from collections import Counter


# BM25 默认停用词
DEFAULT_STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "should", "could", "may", "might", "must", "can", "this",
    "that", "these", "those", "it", "its", "they", "them", "their",
    "i", "you", "he", "she", "we", "what", "which", "who", "whom",
    "if", "else", "when", "where", "how", "why", "not", "no", "so",
    "up", "down", "out", "about", "into", "over", "after", "before"
}


@dataclass
class SparseEncodingResult:
    """稀疏编码操作的结果。

    Attributes:
        chunk_id: 编码块的 ID。
        term_weights: 词到 BM25 权重的映射字典。
        metadata: 附加编码元数据。
    """

    chunk_id: str
    term_weights: Dict[str, float]
    metadata: Dict[str, Any]


@dataclass
class CorpusStatistics:
    """BM25 的语料库级统计信息。

    Attributes:
        document_count: 文档数量。
        avg_doc_length: 平均文档长度。
        document_frequencies: 每个词的文档频率。
    """

    document_count: int = 0
    avg_doc_length: float = 0.0
    document_frequencies: Dict[str, int] = field(default_factory=dict)


class SparseEncoder:
    """将块转换为稀疏词权重向量的编码器。

    此编码器为每个块生成 BM25 风格的词权重，
    适用于基于关键词的检索。

    Attributes:
        stopwords: 要过滤的停用词集合。
        min_term_length: 包含的最小词长度。
        max_term_length: 包含的最大词长度。
    """

    def __init__(
        self,
        stopwords: Optional[Set[str]] = None,
        min_term_length: int = 2,
        max_term_length: int = 50
    ):
        """初始化 SparseEncoder。

        Args:
            stopwords: 要过滤的停用词集合（默认：DEFAULT_STOPWORDS）。
            min_term_length: 最小词长度（默认：2）。
            max_term_length: 最大词长度（默认：50）。
        """
        self.stopwords = stopwords or DEFAULT_STOPWORDS
        self.min_term_length = min_term_length
        self.max_term_length = max_term_length
        self._corpus_stats: Optional[CorpusStatistics] = None

    def encode(self, chunk) -> SparseEncodingResult:
        """将单个块编码为稀疏词权重。

        Args:
            chunk: 要编码的块（必须具有 id 和 text 属性）。

        Returns:
            包含词权重的 SparseEncodingResult。

        Raises:
            ValueError: 如果块文本为空。
        """
        if not chunk.text or not chunk.text.strip():
            raise ValueError(f"无法编码空块: {chunk.id}")

        term_weights = self._compute_term_weights(chunk.text)

        return SparseEncodingResult(
            chunk_id=chunk.id,
            term_weights=term_weights,
            metadata={
                "chunk_id": chunk.id,
                "text_length": len(chunk.text),
                "term_count": len(term_weights),
            }
        )

    def encode_batch(self, chunks: List) -> List[SparseEncodingResult]:
        """将多个块编码为稀疏词权重。

        Args:
            chunks: 要编码的块列表。

        Returns:
            每个块的 SparseEncodingResult 列表。
        """
        return [self.encode(chunk) for chunk in chunks]

    def compute_corpus_statistics(self, chunks: List) -> CorpusStatistics:
        """从块计算语料库级统计信息。

        这是 BM25 评分所需的。

        Args:
            chunks: 块列表。

        Returns:
            包含文档频率和平均长度的 CorpusStatistics。
        """
        doc_count = len(chunks)
        total_length = 0
        doc_freqs: Counter = Counter()

        for chunk in chunks:
            if not chunk.text:
                continue

            total_length += len(chunk.text)
            terms = self._tokenize(chunk.text)
            # 统计文档频率（每个文档的唯一词）
            unique_terms = set(terms)
            for term in unique_terms:
                doc_freqs[term] += 1

        avg_length = total_length / doc_count if doc_count > 0 else 0

        self._corpus_stats = CorpusStatistics(
            document_count=doc_count,
            avg_doc_length=avg_length,
            document_frequencies=dict(doc_freqs)
        )

        return self._corpus_stats

    def _tokenize(self, text: str) -> List[str]:
        """将文本分词为词。

        Args:
            text: 要分词的文本。

        Returns:
            小写词列表。
        """
        # 简单分词：小写，仅保留字母数字
        text = text.lower()
        # 按非字母数字分割
        tokens = re.findall(r'\b[a-z0-9]+\b', text)

        # 按长度和停用词过滤
        filtered = []
        for token in tokens:
            if (self.min_term_length <= len(token) <= self.max_term_length
                and token not in self.stopwords):
                filtered.append(token)

        return filtered

    def _compute_term_weights(self, text: str) -> Dict[str, float]:
        """使用 TF（词频）计算词权重。

        对于 BM25，我们计算 TF * IDF 权重，但 IDF 需要
        语料库统计信息。此方法返回可以在以后与 IDF 结合的 TF 权重。

        Args:
            text: 要计算权重的文本。

        Returns:
            词到权重的映射字典。
        """
        terms = self._tokenize(text)
        if not terms:
            return {}

        # 统计词频
        term_counts = Counter(terms)
        total_terms = len(terms)

        # 计算归一化词频
        weights = {}
        for term, count in term_counts.items():
            # TF = count / total_terms (归一化)
            # 也可以使用 log(1 + count) 或其他 TF 变体
            weights[term] = count / total_terms

        return weights

    def compute_bm25_weights(
        self,
        chunk,
        corpus_stats: Optional[CorpusStatistics] = None
    ) -> SparseEncodingResult:
        """为块计算完整的 BM25 权重。

        Args:
            chunk: 要编码的块。
            corpus_stats: 用于 IDF 计算的可选语料库统计信息。

        Returns:
            带有 BM25 权重的 SparseEncodingResult。

        Raises:
            ValueError: 如果语料库统计信息不可用。
        """
        if corpus_stats is None:
            corpus_stats = self._corpus_stats

        if corpus_stats is None:
            raise ValueError("BM25 权重需要语料库统计信息")

        term_weights = self._compute_term_weights(chunk.text)
        bm25_weights = {}

        # BM25 参数
        k1 = 1.5  # 词频饱和度
        b = 0.75  # 长度归一化

        doc_length = len(chunk.text)

        for term, tf in term_weights.items():
            # IDF: log((N - df + 0.5) / (df + 0.5))
            df = corpus_stats.document_frequencies.get(term, 0)
            if df == 0:
                idf = 0
            else:
                idf = math.log(
                    (corpus_stats.document_count - df + 0.5) /
                    (df + 0.5) + 1
                )

            # BM25 权重
            bm25_weights[term] = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_length / corpus_stats.avg_doc_length))

        return SparseEncodingResult(
            chunk_id=chunk.id,
            term_weights=bm25_weights,
            metadata={
                "chunk_id": chunk.id,
                "text_length": doc_length,
                "term_count": len(bm25_weights),
                "scoring": "bm25",
            }
        )

    def get_corpus_statistics(self) -> Optional[CorpusStatistics]:
        """获取缓存的语料库统计信息。

        Returns:
            如果可用则返回 CorpusStatistics，否则返回 None。
        """
        return self._corpus_stats


class SparseEncoderFactory:
    """用于创建 SparseEncoder 实例的工厂类。"""

    @staticmethod
    def create(
        stopwords: Optional[Set[str]] = None,
        min_term_length: int = 2,
        max_term_length: int = 50
    ) -> SparseEncoder:
        """创建 SparseEncoder 实例。

        Args:
            stopwords: 可选的自定义停用词。
            min_term_length: 最小词长度。
            max_term_length: 最大词长度。

        Returns:
            配置好的 SparseEncoder 实例。
        """
        return SparseEncoder(
            stopwords=stopwords,
            min_term_length=min_term_length,
            max_term_length=max_term_length
        )