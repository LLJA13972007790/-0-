"""BM25Indexer往返测试（构建、保存、加载、查询）单元测试。"""

import pytest
import tempfile
import os

from src.ingestion.storage.bm25_indexer import (
    BM25Indexer,
    BM25IndexerFactory,
    BM25Document,
)


class TestBM25IndexerBuild:
    """构建BM25索引测试。"""

    def test_build_basic_index(self):
        """测试构建基本索引。"""
        indexer = BM25Indexer()

        chunk_ids = ["chunk_1", "chunk_2", "chunk_3"]
        term_weights = [
            {"python": 0.5, "tutorial": 0.3},
            {"python": 0.4, "guide": 0.6},
            {"java": 0.5, "tutorial": 0.5},
        ]

        indexer.build(chunk_ids, term_weights)

        stats = indexer.get_stats()
        assert stats["document_count"] == 3
        assert stats["unique_terms"] > 0

    def test_build_empty(self):
        """测试用空数据构建。"""
        indexer = BM25Indexer()

        indexer.build([], [])

        stats = indexer.get_stats()
        assert stats["document_count"] == 0

    def test_build_mismatched_lengths_raises(self):
        """测试长度不匹配时抛出错误。"""
        indexer = BM25Indexer()

        with pytest.raises(ValueError):
            indexer.build(["chunk_1", "chunk_2"], [{"term": 0.5}])


class TestBM25IndexerQuery:
    """查询BM25索引测试。"""

    def test_query_returns_top_k(self):
        """测试查询返回top K结果。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1", "doc_2", "doc_3"]
        term_weights = [
            {"python": 0.5, "tutorial": 0.5},
            {"java": 0.5, "guide": 0.5},
            {"python": 0.3, "java": 0.3, "tutorial": 0.4},
        ]

        indexer.build(chunk_ids, term_weights)

        results = indexer.query(["python"], top_k=2)

        assert len(results) <= 2
        assert all(isinstance(r[0], str) for r in results)
        assert all(isinstance(r[1], float) for r in results)

    def test_query_stable_for_same_input(self):
        """测试相同输入的查询返回稳定结果。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1", "doc_2", "doc_3"]
        term_weights = [
            {"python": 0.5, "tutorial": 0.5},
            {"python": 0.4, "guide": 0.6},
            {"python": 0.3, "java": 0.3},
        ]

        indexer.build(chunk_ids, term_weights)

        results1 = indexer.query(["python"], top_k=3)
        results2 = indexer.query(["python"], top_k=3)

        # 结果应有相同的ID，顺序相同
        assert [r[0] for r in results1] == [r[0] for r in results2]

    def test_query_empty_index_returns_empty(self):
        """测试查询空索引返回空结果。"""
        indexer = BM25Indexer()
        indexer.build([], [])

        results = indexer.query(["python"], top_k=5)

        assert results == []

    def test_query_unknown_term_returns_empty(self):
        """测试查询未知词项返回空。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1"]
        term_weights = [{"python": 0.5}]

        indexer.build(chunk_ids, term_weights)

        results = indexer.query(["nonexistent_term"], top_k=5)

        assert results == []


class TestBM25IndexerRoundtrip:
    """保存/加载往返测试。"""

    def test_save_and_load(self, tmp_path):
        """测试保存和加载索引。"""
        indexer = BM25Indexer(storage_dir=str(tmp_path))

        chunk_ids = ["doc_1", "doc_2", "doc_3"]
        term_weights = [
            {"python": 0.5, "tutorial": 0.5},
            {"java": 0.5, "guide": 0.5},
            {"python": 0.3, "java": 0.3, "tutorial": 0.4},
        ]

        indexer.build(chunk_ids, term_weights)

        # 保存
        saved_path = indexer.save("test_collection")
        assert os.path.exists(saved_path)

        # 清除并重新加载
        indexer.clear()
        loaded = indexer.load("test_collection")

        assert loaded is True

        # 加载后查询应工作
        results = indexer.query(["python"], top_k=3)
        assert len(results) > 0

    def test_load_nonexistent_returns_false(self, tmp_path):
        """测试加载不存在的索引返回False。"""
        indexer = BM25Indexer(storage_dir=str(tmp_path))

        result = indexer.load("nonexistent_collection")

        assert result is False

    def test_roundtrip_query_stability(self, tmp_path):
        """测试往返后查询结果稳定。"""
        indexer = BM25Indexer(storage_dir=str(tmp_path))

        chunk_ids = ["a", "b", "c", "d"]
        term_weights = [
            {"word": 0.5},
            {"word": 0.3},
            {"word": 0.7},
            {"word": 0.1},
        ]

        indexer.build(chunk_ids, term_weights)
        original_results = indexer.query(["word"], top_k=4)

        # 保存并加载
        indexer.save("stable_collection")
        indexer.clear()
        indexer.load("stable_collection")

        loaded_results = indexer.query(["word"], top_k=4)

        # 应返回相同的ID和分数
        assert [r[0] for r in original_results] == [r[0] for r in loaded_results]
        assert [r[1] for r in original_results] == [r[1] for r in loaded_results]


class TestBM25IndexerFactory:
    """BM25IndexerFactory测试。"""

    def test_create_default(self):
        """测试工厂创建带默认值的indexer。"""
        indexer = BM25IndexerFactory.create()

        assert isinstance(indexer, BM25Indexer)
        assert indexer.k1 == 1.5
        assert indexer.b == 0.75

    def test_create_custom_params(self):
        """测试工厂创建带自定义参数的indexer。"""
        indexer = BM25IndexerFactory.create(k1=2.0, b=0.8)

        assert indexer.k1 == 2.0
        assert indexer.b == 0.8


class TestBM25IndexerEdgeCases:
    """BM25Indexer边缘情况测试。"""

    def test_query_with_empty_term_list(self):
        """测试用空词项列表查询。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1"]
        term_weights = [{"python": 0.5}]

        indexer.build(chunk_ids, term_weights)

        results = indexer.query([], top_k=5)

        # 空查询应返回空或优雅处理
        assert isinstance(results, list)

    def test_query_with_top_k_zero(self):
        """测试用top_k=0查询。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1"]
        term_weights = [{"python": 0.5}]

        indexer.build(chunk_ids, term_weights)

        results = indexer.query(["python"], top_k=0)

        assert results == []

    def test_clear_after_build(self):
        """测试清除移除所有文档。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1", "doc_2"]
        term_weights = [{"python": 0.5}, {"java": 0.5}]

        indexer.build(chunk_ids, term_weights)
        assert indexer.get_stats()["document_count"] == 2

        indexer.clear()
        assert indexer.get_stats()["document_count"] == 0

    def test_get_stats(self):
        """测试获取索引统计。"""
        indexer = BM25Indexer()

        chunk_ids = ["doc_1", "doc_2", "doc_3"]
        term_weights = [
            {"python": 0.5, "tutorial": 0.5},
            {"java": 0.5, "guide": 0.5},
            {"python": 0.3, "java": 0.3},
        ]

        indexer.build(chunk_ids, term_weights)
        stats = indexer.get_stats()

        assert stats["document_count"] == 3
        assert stats["avg_doc_length"] > 0
        assert "unique_terms" in stats

    def test_multiple_save_overwrites(self, tmp_path):
        """测试保存两次覆盖索引。"""
        indexer = BM25Indexer(storage_dir=str(tmp_path))

        # 构建并保存第一个索引
        indexer.build(["doc_1"], [{"term": 0.5}])
        indexer.save("collection")

        # 构建新索引并保存
        indexer.build(["doc_1", "doc_2"], [{"a": 0.5}, {"b": 0.5}])
        indexer.save("collection")

        # 加载应有第二个索引
        indexer.clear()
        indexer.load("collection")

        stats = indexer.get_stats()
        assert stats["document_count"] == 2