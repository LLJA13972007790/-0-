"""VectorUpserter幂等性单元测试。"""

import pytest

from src.ingestion.storage.vector_upserter import (
    VectorUpserter,
    VectorUpserterFactory,
    UpsertRecord,
    UpsertResult,
)


class TestVectorUpserterIdGeneration:
    """块ID生成测试。"""

    def test_generate_chunk_id_format(self):
        """测试生成的ID具有正确格式。"""
        upserter = VectorUpserter()

        chunk_id = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="一些文本内容。"
        )

        assert chunk_id.startswith("chunk_")
        assert len(chunk_id) > 10

    def test_same_input_same_id(self):
        """测试相同输入产生相同ID。"""
        upserter = VectorUpserter()

        id1 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="相同内容。"
        )

        id2 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="相同内容。"
        )

        assert id1 == id2

    def test_different_content_different_id(self):
        """测试不同内容产生不同ID。"""
        upserter = VectorUpserter()

        id1 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="内容A"
        )

        id2 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="内容B"
        )

        assert id1 != id2

    def test_different_source_path_different_id(self):
        """测试不同源路径产生不同ID。"""
        upserter = VectorUpserter()

        id1 = upserter.generate_chunk_id(
            source_path="/path/to/doc1.pdf",
            section_path="section_1",
            content="相同内容"
        )

        id2 = upserter.generate_chunk_id(
            source_path="/path/to/doc2.pdf",
            section_path="section_1",
            content="相同内容"
        )

        assert id1 != id2

    def test_different_section_path_different_id(self):
        """测试不同节路径产生不同ID。"""
        upserter = VectorUpserter()

        id1 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_1",
            content="相同内容"
        )

        id2 = upserter.generate_chunk_id(
            source_path="/path/to/doc.pdf",
            section_path="section_2",
            content="相同内容"
        )

        assert id1 != id2


class TestVectorUpserterIdempotency:
    """幂等性upsert行为测试。"""

    def test_upsert_new_record(self):
        """测试插入新记录。"""
        upserter = VectorUpserter()

        result = upserter.upsert(
            chunk_id="new_chunk",
            text="新内容",
            dense_vector=[0.1, 0.2],
            metadata={"key": "value"}
        )

        assert result.success is True
        assert result.updated is False
        assert upserter.exists("new_chunk") is True

    def test_upsert_same_id_twice(self):
        """测试两次插入相同ID更新（幂等）。"""
        upserter = VectorUpserter()

        # 第一次插入
        result1 = upserter.upsert(
            chunk_id="same_chunk",
            text="原始内容",
            dense_vector=[0.1, 0.2]
        )
        assert result1.success is True
        assert result1.updated is False

        # 第二次插入相同ID
        result2 = upserter.upsert(
            chunk_id="same_chunk",
            text="更新内容",
            dense_vector=[0.3, 0.4]
        )
        assert result2.success is True
        assert result2.updated is True

        # 验证数据已更新
        record = upserter.get("same_chunk")
        assert record.text == "更新内容"
        assert record.dense_vector == [0.3, 0.4]

    def test_idempotent_twice_same_result(self):
        """测试两次插入相同内容给出相同最终状态。"""
        upserter = VectorUpserter()

        chunk_id = upserter.generate_chunk_id(
            source_path="/path/doc.pdf",
            section_path="1",
            content="相同内容"
        )

        # 插入两次
        upserter.upsert(chunk_id=chunk_id, text="相同内容", dense_vector=[1.0, 2.0])
        upserter.upsert(chunk_id=chunk_id, text="相同内容", dense_vector=[1.0, 2.0])

        # 应只有一条记录
        assert upserter.exists(chunk_id)
        assert len(upserter.get_all_ids()) == 1

    def test_upsert_different_id_different_record(self):
        """测试插入不同ID创建不同记录。"""
        upserter = VectorUpserter()

        upserter.upsert(chunk_id="chunk_1", text="内容1")
        upserter.upsert(chunk_id="chunk_2", text="内容2")

        assert len(upserter.get_all_ids()) == 2
        assert upserter.get("chunk_1").text == "内容1"
        assert upserter.get("chunk_2").text == "内容2"


class TestVectorUpserterBatch:
    """批量upsert操作测试。"""

    def test_upsert_batch(self):
        """测试批量upsert。"""
        upserter = VectorUpserter()

        records = [
            UpsertRecord(chunk_id="batch_1", text="文本1"),
            UpsertRecord(chunk_id="batch_2", text="文本2"),
            UpsertRecord(chunk_id="batch_3", text="文本3"),
        ]

        results = upserter.upsert_batch(records)

        assert len(results) == 3
        assert all(r.success for r in results)
        assert len(upserter.get_all_ids()) == 3

    def test_upsert_batch_idempotent(self):
        """测试批量upsert是幂等的。"""
        upserter = VectorUpserter()

        records = [
            UpsertRecord(chunk_id="batch_1", text="文本1"),
            UpsertRecord(chunk_id="batch_1", text="文本1更新"),  # 相同ID
        ]

        results = upserter.upsert_batch(records)

        assert results[0].updated is False
        assert results[1].updated is True
        assert len(upserter.get_all_ids()) == 1


class TestVectorUpserterDelete:
    """删除操作测试。"""

    def test_delete_existing(self):
        """测试删除已存在的记录。"""
        upserter = VectorUpserter()
        upserter.upsert(chunk_id="to_delete", text="内容")

        result = upserter.delete("to_delete")

        assert result is True
        assert upserter.exists("to_delete") is False

    def test_delete_nonexistent(self):
        """测试删除不存在的记录。"""
        upserter = VectorUpserter()

        result = upserter.delete("nonexistent")

        assert result is False


class TestVectorUpserterFactory:
    """VectorUpserterFactory测试。"""

    def test_create_with_collection(self):
        """测试工厂创建带集合的upserter。"""
        upserter = VectorUpserterFactory.create(collection="test_collection")

        assert isinstance(upserter, VectorUpserter)

    def test_create_default_collection(self):
        """测试工厂创建带默认集合的upserter。"""
        upserter = VectorUpserterFactory.create()

        assert isinstance(upserter, VectorUpserter)


class TestVectorUpserterEdgeCases:
    """VectorUpserter边缘情况测试。"""

    def test_upsert_with_empty_text(self):
        """测试插入空文本。"""
        upserter = VectorUpserter()

        result = upserter.upsert(chunk_id="empty_text", text="")

        assert result.success is True
        assert upserter.get("empty_text").text == ""

    def test_upsert_with_none_vectors(self):
        """测试没有向量的插入。"""
        upserter = VectorUpserter()

        result = upserter.upsert(
            chunk_id="no_vectors",
            text="仅内容"
        )

        assert result.success is True
        record = upserter.get("no_vectors")
        assert record.dense_vector is None
        assert record.sparse_vector is None

    def test_clear(self):
        """测试清除所有记录。"""
        upserter = VectorUpserter()

        upserter.upsert(chunk_id="chunk_1", text="文本1")
        upserter.upsert(chunk_id="chunk_2", text="文本2")

        upserter.clear()

        assert len(upserter.get_all_ids()) == 0

    def test_get_nonexistent(self):
        """测试获取不存在的记录。"""
        upserter = VectorUpserter()

        record = upserter.get("nonexistent")

        assert record is None

    def test_content_change_different_id(self):
        """测试内容变更产生不同ID。"""
        upserter = VectorUpserter()

        id1 = upserter.generate_chunk_id(
            source_path="/path/doc.pdf",
            section_path="1",
            content="原始"
        )

        id2 = upserter.generate_chunk_id(
            source_path="/path/doc.pdf",
            section_path="1",
            content="修改"
        )

        assert id1 != id2