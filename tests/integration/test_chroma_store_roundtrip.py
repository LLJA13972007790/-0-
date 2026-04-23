"""使用实际ChromaDB的ChromaStore集成测试。

这些测试需要ChromaDB已安装并可用。
测试upsert和query往返功能。
"""

import pytest
import tempfile
import shutil
from pathlib import Path

# 如果ChromaDB不可用则跳过
pytest.importorskip("chromadb")

from src.core.settings import VectorStoreConfig
from src.libs.vector_store.base_vector_store import VectorRecord
from src.libs.vector_store.chroma_store import ChromaStore, create_vector_store
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class TestChromaStoreIntegration:
    """ChromaStore集成测试。"""

    @pytest.fixture
    def temp_dir(self):
        """为ChromaDB持久化创建临时目录。"""
        temp_path = tempfile.mkdtemp()
        yield temp_path
        # 清理
        shutil.rmtree(temp_path, ignore_errors=True)

    @pytest.fixture
    def chroma_store(self, temp_dir):
        """使用临时目录创建ChromaStore实例。"""
        config = VectorStoreConfig(
            provider="chroma",
            persist_directory=temp_dir,
            collection_name="test_collection",
        )
        store = ChromaStore(config)
        yield store
        store.close()

    def test_upsert_single_record(self, chroma_store):
        """upsert()应存储单个记录。"""
        record = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="测试文档",
            metadata={"source": "test"},
        )

        chroma_store.upsert([record])

        # 查询验证
        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=1)

        assert len(result.records) >= 1
        assert result.records[0].id == "doc1"

    def test_upsert_multiple_records(self, chroma_store):
        """upsert()应存储多个记录。"""
        records = [
            VectorRecord(id="doc1", vector=[0.1, 0.2, 0.3], text="文档1"),
            VectorRecord(id="doc2", vector=[0.4, 0.5, 0.6], text="文档2"),
            VectorRecord(id="doc3", vector=[0.7, 0.8, 0.9], text="文档3"),
        ]

        chroma_store.upsert(records)

        # 查询验证所有都已存储
        result = chroma_store.query(vector=[0.5, 0.5, 0.5], top_k=3)

        assert len(result.records) == 3
        result_ids = {r.id for r in result.records}
        assert result_ids == {"doc1", "doc2", "doc3"}

    def test_query_returns_top_k(self, chroma_store):
        """query()应返回top_k结果。"""
        # 插入具有不同向量的记录
        records = [
            VectorRecord(id="close", vector=[0.1, 0.1, 0.1], text="接近查询"),
            VectorRecord(id="medium", vector=[0.5, 0.5, 0.5], text="中等距离"),
            VectorRecord(id="far", vector=[0.9, 0.9, 0.9], text="远离查询"),
        ]
        chroma_store.upsert(records)

        # 查询前2个
        result = chroma_store.query(vector=[0.1, 0.1, 0.1], top_k=2)

        assert len(result.records) == 2
        # "close"应是第一个
        assert result.records[0].id == "close"

    def test_query_with_scores(self, chroma_store):
        """query()应返回相似度分数。"""
        records = [
            VectorRecord(id="doc1", vector=[0.1, 0.2, 0.3], text="测试"),
        ]
        chroma_store.upsert(records)

        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=1)

        assert result.scores is not None
        assert len(result.scores) == 1
        # 相同向量应有高分数（接近1）
        assert result.scores[0] > 0.9

    def test_query_empty_vector_raises_error(self, chroma_store):
        """query()对空向量应抛出错误。"""
        with pytest.raises(ValueError, match="不能为空"):
            chroma_store.query(vector=[], top_k=1)

    def test_upsert_empty_list(self, chroma_store):
        """空列表的upsert()不应抛出。"""
        # 不应抛出
        chroma_store.upsert([])

    def test_idempotent_upsert(self, chroma_store):
        """两次upsert()相同记录应是幂等的。"""
        record = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="测试文档",
        )

        # 插入两次
        chroma_store.upsert([record])
        chroma_store.upsert([record])

        # 应只有一条记录
        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=10)
        doc1_count = sum(1 for r in result.records if r.id == "doc1")
        assert doc1_count == 1

    def test_update_existing_record(self, chroma_store):
        """upsert()应更新具有相同ID的现有记录。"""
        record1 = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="原始文本",
        )
        record2 = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="更新文本",
        )

        chroma_store.upsert([record1])
        chroma_store.upsert([record2])

        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=1)

        # 应有更新文本
        assert result.records[0].text == "更新文本"

    def test_persistence_across_instances(self, temp_dir):
        """记录应在ChromaStore实例间持久化。"""
        config = VectorStoreConfig(
            provider="chroma",
            persist_directory=temp_dir,
            collection_name="test_collection",
        )

        # 创建第一个存储并插入
        store1 = ChromaStore(config)
        store1.upsert([VectorRecord(id="doc1", vector=[0.1, 0.2], text="测试")])
        store1.close()

        # 使用相同配置创建新存储
        store2 = ChromaStore(config)
        result = store2.query(vector=[0.1, 0.2], top_k=1)
        store2.close()

        # 应找到第一个存储的记录
        assert len(result.records) >= 1


class TestChromaStoreFactory:
    """测试Chroma的VectorStoreFactory路由。"""

    def test_factory_routes_to_chroma(self):
        """当提供商是'chroma'时，工厂应路由到Chroma。"""
        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test_chroma",
            collection_name="test",
        )

        # 这会尝试导入chromadb - 如果不可用则跳过
        pytest.importorskip("chromadb")

        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_vector_store.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = VectorStoreFactory.create(config)

            mock_module.create_vector_store.assert_called_once_with(config)


class TestCreateChromaStore:
    """测试create_vector_store工厂函数。"""

    def test_create_chroma_store(self):
        """create_vector_store应创建ChromaStore实例。"""
        pytest.importorskip("chromadb")

        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test_chroma",
            collection_name="test",
        )
        store = create_vector_store(config)
        assert isinstance(store, ChromaStore)


class TestChromaStoreMetadata:
    """测试ChromaStore中的元数据处理。"""

    def test_upsert_with_metadata(self, chroma_store):
        """upsert()应存储元数据。"""
        record = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="测试",
            metadata={"source": "test", "page": 1},
        )

        chroma_store.upsert([record])
        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=1)

        assert result.records[0].metadata is not None
        assert result.records[0].metadata["source"] == "test"

    def test_upsert_without_metadata(self, chroma_store):
        """upsert()应处理没有元数据的记录。"""
        record = VectorRecord(
            id="doc1",
            vector=[0.1, 0.2, 0.3],
            text="测试",
        )

        chroma_store.upsert([record])
        result = chroma_store.query(vector=[0.1, 0.2, 0.3], top_k=1)

        # 应仍能工作
        assert result.records[0].id == "doc1"


# 工厂测试所需
from unittest.mock import patch, MagicMock