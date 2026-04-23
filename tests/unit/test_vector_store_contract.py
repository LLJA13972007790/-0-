"""VectorStore工厂测试。"""

import pytest
from unittest.mock import patch

from src.core.settings import VectorStoreConfig
from src.libs.vector_store.base_vector_store import BaseVectorStore, VectorRecord, QueryResult
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class FakeVectorStore(BaseVectorStore):
    """用于测试的假VectorStore实现。"""

    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.upserted_records: list[VectorRecord] = []
        self.query_count = 0

    def upsert(self, records: list[VectorRecord], trace=None) -> None:
        self._validate_records(records)
        self.upserted_records.extend(records)

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict | None = None,
        trace=None,
    ) -> QueryResult:
        self._validate_vector(vector)
        self.query_count += 1
        # 返回假结果
        return QueryResult(
            records=self.upserted_records[:top_k] if self.upserted_records else [],
            scores=[0.9] * min(top_k, len(self.upserted_records)) if self.upserted_records else [],
        )


class TestVectorStoreFactoryCreate:
    """测试 VectorStoreFactory.create() 路由逻辑。"""

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        config = VectorStoreConfig(provider="unknown_provider", collection_name="test")
        with pytest.raises(ValueError, match="不支持的 VectorStore 提供商"):
            VectorStoreFactory.create(config)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        config = VectorStoreConfig(provider="bad_provider", collection_name="test")
        with pytest.raises(ValueError) as exc_info:
            VectorStoreFactory.create(config)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "chroma" in error_msg

    def test_factory_routes_by_provider(self) -> None:
        """工厂应根据提供商路由到正确的实现。"""
        original_providers = dict(VectorStoreFactory._PROVIDERS)

        try:
            def fake_create(config: VectorStoreConfig) -> BaseVectorStore:
                return FakeVectorStore(config)

            VectorStoreFactory._PROVIDERS = {"fake": "fake_module"}

            with patch(
                "importlib.import_module",
                return_value=type("MockModule", (), {"create_vector_store": fake_create}),
            ):
                config = VectorStoreConfig(provider="fake", collection_name="test")
                store = VectorStoreFactory.create(config)
                assert isinstance(store, FakeVectorStore)
        finally:
            VectorStoreFactory._PROVIDERS = original_providers


class TestBaseVectorStoreInterface:
    """测试 BaseVectorStore 抽象接口。"""

    def test_fake_store_upsert_and_query(self) -> None:
        """假VectorStore应处理upsert和query。"""
        config = VectorStoreConfig(provider="fake", collection_name="test")
        store = FakeVectorStore(config)

        # 插入记录
        records = [
            VectorRecord(id="1", vector=[0.1, 0.2], text="test1"),
            VectorRecord(id="2", vector=[0.3, 0.4], text="test2"),
        ]
        store.upsert(records)

        assert len(store.upserted_records) == 2

        # 查询
        result = store.query(vector=[0.1, 0.2], top_k=2)

        assert isinstance(result, QueryResult)
        assert len(result.records) == 2
        assert store.query_count == 1

    def test_base_store_validates_vector(self) -> None:
        """BaseVectorStore应验证向量格式。"""
        config = VectorStoreConfig(provider="fake", collection_name="test")
        store = FakeVectorStore(config)

        # 不是列表
        with pytest.raises(ValueError, match="必须是列表"):
            store.query(vector="不是列表")

        # 空
        with pytest.raises(ValueError, match="不能为空"):
            store.query(vector=[])

        # 无效元素
        with pytest.raises(ValueError, match="必须是数字"):
            store.query(vector=[0.1, "不是数字"])

    def test_base_store_validates_records(self) -> None:
        """BaseVectorStore应验证记录格式。"""
        config = VectorStoreConfig(provider="fake", collection_name="test")
        store = FakeVectorStore(config)

        # 不是列表
        with pytest.raises(ValueError, match="必须是列表"):
            store.upsert("不是列表")

        # 列表中类型错误
        with pytest.raises(ValueError, match="必须是 VectorRecord"):
            store.upsert([{"id": "1", "vector": [0.1]}])


class TestVectorStoreFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(VectorStoreFactory._PROVIDERS)

        try:
            VectorStoreFactory.register_provider("custom", "mypackage.custom_store")
            assert "custom" in VectorStoreFactory._PROVIDERS
            assert VectorStoreFactory._PROVIDERS["custom"] == "mypackage.custom_store"
        finally:
            VectorStoreFactory._PROVIDERS = original_providers


class TestVectorRecord:
    """测试 VectorRecord 数据类。"""

    def test_vector_record_creation(self) -> None:
        """VectorRecord应存储所有字段。"""
        record = VectorRecord(
            id="test-id",
            vector=[0.1, 0.2, 0.3],
            text="测试文本",
            metadata={"key": "value"},
        )
        assert record.id == "test-id"
        assert record.vector == [0.1, 0.2, 0.3]
        assert record.text == "测试文本"
        assert record.metadata == {"key": "value"}

    def test_vector_record_defaults(self) -> None:
        """VectorRecord可选字段应正确默认值。"""
        record = VectorRecord(id="test-id", vector=[0.1])
        assert record.text is None
        assert record.metadata is None


class TestQueryResult:
    """测试 QueryResult 数据类。"""

    def test_query_result_creation(self) -> None:
        """QueryResult应存储记录和分数。"""
        records = [VectorRecord(id="1", vector=[0.1])]
        result = QueryResult(records=records, scores=[0.9])

        assert len(result.records) == 1
        assert result.scores == [0.9]

    def test_query_result_defaults(self) -> None:
        """QueryResult分数应默认为None。"""
        result = QueryResult(records=[])
        assert result.scores is None


class TestVectorStoreIntegration:
    """VectorStore功能集成测试。"""

    def test_upsert_idempotent(self) -> None:
        """两次插入相同记录应该添加两次（调用者处理去重）。"""
        config = VectorStoreConfig(provider="fake", collection_name="test")
        store = FakeVectorStore(config)

        record = VectorRecord(id="1", vector=[0.1])
        store.upsert([record])
        store.upsert([record])

        assert len(store.upserted_records) == 2

    def test_query_respects_top_k(self) -> None:
        """查询应返回最多top_k个结果。"""
        config = VectorStoreConfig(provider="fake", collection_name="test")
        store = FakeVectorStore(config)

        # 添加多条记录
        for i in range(10):
            store.upsert([VectorRecord(id=str(i), vector=[float(i) * 0.1])])

        result = store.query(vector=[0.5], top_k=3)

        assert len(result.records) == 3
        assert len(result.scores) == 3