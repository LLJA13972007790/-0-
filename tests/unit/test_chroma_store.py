"""使用模拟ChromaDB客户端的ChromaStore单元测试。

这些测试验证ChromaStore实现而不需要实际的ChromaDB。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock

from src.core.settings import VectorStoreConfig
from src.libs.vector_store.base_vector_store import VectorRecord, QueryResult
from src.libs.vector_store.chroma_store import ChromaStore, create_vector_store
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


@pytest.fixture
def mock_chroma_modules():
    """模拟chromadb和chromadb.config模块。"""
    mock_chroma = MagicMock()
    mock_chroma_config = MagicMock()
    mock_chroma.config.Settings = MagicMock()

    with patch.dict("sys.modules", {
        "chromadb": mock_chroma,
        "chromadb.config": mock_chroma_config,
    }):
        yield mock_chroma


class TestChromaStoreUnit:
    """使用模拟ChromaDB的ChromaStore单元测试。"""

    @pytest.fixture
    def store(self, mock_chroma_modules):
        """使用模拟的chromadb创建ChromaStore。"""
        mock_chroma = mock_chroma_modules
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_chroma.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        store = ChromaStore(VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test",
            collection_name="test",
        ))
        store._client = mock_client
        store._collection = mock_collection
        yield store

    def test_upsert_validates_records(self, store):
        """upsert()应验证记录格式。"""
        # 非列表应抛出
        with pytest.raises(ValueError, match="必须是列表"):
            store.upsert("不是列表")

        # 记录不是VectorRecord应抛出
        with pytest.raises(ValueError, match="必须是 VectorRecord"):
            store.upsert([{"id": "doc1", "vector": [0.1]}])

    def test_upsert_empty_list(self, store):
        """空列表的upsert()不应抛出。"""
        # 不应抛出
        store.upsert([])

    def test_query_validates_vector(self, store):
        """query()应验证向量格式。"""
        # 空向量应抛出
        with pytest.raises(ValueError, match="不能为空"):
            store.query(vector=[], top_k=1)

        # 非列表应抛出
        with pytest.raises(ValueError, match="必须是列表"):
            store.query(vector="不是列表", top_k=1)

    def test_upsert_calls_chroma_with_correct_args(self, store, mock_chroma_modules):
        """upsert()应以正确的参数调用ChromaDB。"""
        records = [
            VectorRecord(id="doc1", vector=[0.1, 0.2], text="测试文本"),
        ]

        store.upsert(records)

        mock_client = mock_chroma_modules.PersistentClient.return_value
        mock_collection = mock_client.get_or_create_collection.return_value
        mock_collection.upsert.assert_called_once()
        call_kwargs = mock_collection.upsert.call_args[1]

        assert call_kwargs["ids"] == ["doc1"]
        assert call_kwargs["embeddings"] == [[0.1, 0.2]]
        assert call_kwargs["documents"] == ["测试文本"]

    def test_query_returns_query_result(self, store, mock_chroma_modules):
        """query()应返回QueryResult。"""
        mock_client = mock_chroma_modules.PersistentClient.return_value
        mock_collection = mock_client.get_or_create_collection.return_value
        mock_collection.query.return_value = {
            "ids": [["doc1", "doc2"]],
            "embeddings": [[[0.1, 0.2], [0.3, 0.4]]],
            "documents": [["文本1", "文本2"]],
            "metadatas": [[{"source": "test1"}, {"source": "test2"}]],
            "distances": [[0.1, 0.2]],
        }

        result = store.query(vector=[0.1, 0.2], top_k=2)

        assert isinstance(result, QueryResult)
        assert len(result.records) == 2
        assert result.records[0].id == "doc1"
        assert result.records[1].id == "doc2"
        assert result.scores is not None
        assert len(result.scores) == 2

    def test_query_handles_empty_results(self, store, mock_chroma_modules):
        """query()应优雅地处理空结果。"""
        mock_client = mock_chroma_modules.PersistentClient.return_value
        mock_collection = mock_client.get_or_create_collection.return_value
        mock_collection.query.return_value = {
            "ids": [[]],
            "embeddings": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        result = store.query(vector=[0.1, 0.2], top_k=2)

        assert isinstance(result, QueryResult)
        assert len(result.records) == 0

    def test_query_converts_distances_to_scores(self, store, mock_chroma_modules):
        """query()应将距离转换为相似度分数。"""
        mock_client = mock_chroma_modules.PersistentClient.return_value
        mock_collection = mock_client.get_or_create_collection.return_value
        mock_collection.query.return_value = {
            "ids": [["doc1"]],
            "embeddings": [[[0.1, 0.2]]],
            "documents": [["文本"]],
            "metadatas": [[{}]],
            "distances": [[0.0]],  # 完全匹配
        }

        result = store.query(vector=[0.1, 0.2], top_k=1)

        assert result.scores[0] == pytest.approx(1.0)

    def test_upsert_handles_none_text(self, store, mock_chroma_modules):
        """upsert()应处理文本为None的记录。"""
        records = [
            VectorRecord(id="doc1", vector=[0.1, 0.2], text=None),
        ]

        store.upsert(records)

        mock_client = mock_chroma_modules.PersistentClient.return_value
        mock_collection = mock_client.get_or_create_collection.return_value
        # 应对None文本使用空字符串
        call_kwargs = mock_collection.upsert.call_args[1]
        assert call_kwargs["documents"] == [""]


class TestChromaStoreFactory:
    """测试Chroma的VectorStoreFactory路由。"""

    def test_factory_routes_to_chroma(self):
        """当提供商是'chroma'时，工厂应路由到Chroma。"""
        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test",
            collection_name="test",
        )

        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_vector_store.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = VectorStoreFactory.create(config)

            mock_module.create_vector_store.assert_called_once_with(config)

    def test_factory_raises_for_unknown_provider(self):
        """对于未知提供商，工厂应抛出ValueError。"""
        config = VectorStoreConfig(
            provider="unknown",
            persist_directory="/tmp/test",
            collection_name="test",
        )

        with pytest.raises(ValueError) as exc_info:
            VectorStoreFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()
        assert "chroma" in error_msg


class TestCreateChromaStore:
    """测试create_vector_store工厂函数。"""

    def test_create_chroma_store(self):
        """create_vector_store应创建ChromaStore实例。"""
        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test",
            collection_name="test",
        )
        store = create_vector_store(config)
        assert isinstance(store, ChromaStore)


class TestChromaStoreConfig:
    """测试ChromaStore配置处理。"""

    def test_uses_config_persist_directory(self, mock_chroma_modules):
        """ChromaStore应使用配置中的persist_directory。"""
        mock_chroma = mock_chroma_modules
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_chroma.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/custom/path",
            collection_name="test",
        )
        store = ChromaStore(config)
        # 触发集合初始化
        _ = store._get_collection()

        mock_chroma.PersistentClient.assert_called_once()
        call_kwargs = mock_chroma.PersistentClient.call_args[1]
        assert call_kwargs["path"] == "/custom/path"

    def test_uses_config_collection_name(self, mock_chroma_modules):
        """ChromaStore应使用配置中的collection_name。"""
        mock_chroma = mock_chroma_modules
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_chroma.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        config = VectorStoreConfig(
            provider="chroma",
            persist_directory="/tmp/test",
            collection_name="my_collection",
        )
        store = ChromaStore(config)
        # 触发集合初始化
        _ = store._get_collection()

        mock_client.get_or_create_collection.assert_called_once()
        call_kwargs = mock_client.get_or_create_collection.call_args[1]
        assert call_kwargs["name"] == "my_collection"

    def test_default_persist_directory(self, mock_chroma_modules):
        """如果未设置，ChromaStore应使用默认persist_directory。"""
        mock_chroma = mock_chroma_modules
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_chroma.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        config = VectorStoreConfig(
            provider="chroma",
            collection_name="test",
        )
        store = ChromaStore(config)
        # 触发集合初始化
        _ = store._get_collection()

        call_kwargs = mock_chroma.PersistentClient.call_args[1]
        assert call_kwargs["path"] == "data/db/chroma"