"""摄入模型（Document、Chunk、Record）的单元测试。"""

import pytest
import json

from src.ingestion.models import Document, Chunk, Record


class TestDocument:
    """Document 模型的测试。"""

    def test_create_document(self):
        """测试使用必需字段创建 Document。"""
        doc = Document(
            id="doc_001",
            text="这是一个测试文档。",
            metadata={"source": "test"}
        )
        assert doc.id == "doc_001"
        assert doc.text == "这是一个测试文档。"
        assert doc.metadata == {"source": "test"}

    def test_document_to_dict(self):
        """测试 Document 序列化为字典。"""
        doc = Document(
            id="doc_001",
            text="测试内容",
            metadata={"author": "tester"}
        )
        result = doc.to_dict()
        assert isinstance(result, dict)
        assert result["id"] == "doc_001"
        assert result["text"] == "测试内容"
        assert result["metadata"] == {"author": "tester"}

    def test_document_to_json(self):
        """测试 Document 序列化为 JSON 字符串。"""
        doc = Document(
            id="doc_002",
            text="JSON 测试",
            metadata={}
        )
        json_str = doc.to_json()
        parsed = json.loads(json_str)
        assert parsed["id"] == "doc_002"
        assert parsed["text"] == "JSON 测试"

    def test_document_from_dict(self):
        """测试从字典反序列化 Document。"""
        data = {
            "id": "doc_003",
            "text": "从字典来",
            "metadata": {"type": "test"}
        }
        doc = Document.from_dict(data)
        assert doc.id == "doc_003"
        assert doc.text == "从字典来"
        assert doc.metadata == {"type": "test"}

    def test_document_from_json(self):
        """测试从 JSON 字符串反序列化 Document。"""
        json_str = '{"id": "doc_004", "text": "从 JSON 来", "metadata": {}}'
        doc = Document.from_json(json_str)
        assert doc.id == "doc_004"
        assert doc.text == "从 JSON 来"

    def test_document_generate_id(self):
        """测试从内容生成 Document ID。"""
        doc1 = Document(id="", text="相同内容")
        doc2 = Document(id="", text="相同内容")
        assert doc1.generate_id() == doc2.generate_id()

        doc3 = Document(id="", text="不同内容")
        assert doc1.generate_id() != doc3.generate_id()

    def test_document_default_metadata(self):
        """测试 Document 默认为空字典元数据。"""
        doc = Document(id="doc_005", text="无元数据")
        assert doc.metadata == {}

    def test_document_field_stability(self):
        """测试 Document 具有稳定的字段结构。"""
        doc = Document(id="doc_006", text="稳定性测试")
        result = doc.to_dict()
        assert set(result.keys()) == {"id", "text", "metadata"}


class TestChunk:
    """Chunk 模型的测试。"""

    def test_create_chunk(self):
        """测试使用必需字段创建 Chunk。"""
        chunk = Chunk(
            id="chunk_001",
            text="这是一个块。",
            metadata={"page": 1},
            start_offset=0,
            end_offset=100
        )
        assert chunk.id == "chunk_001"
        assert chunk.text == "这是一个块。"
        assert chunk.metadata == {"page": 1}
        assert chunk.start_offset == 0
        assert chunk.end_offset == 100

    def test_chunk_to_dict(self):
        """测试 Chunk 序列化为字典。"""
        chunk = Chunk(
            id="chunk_002",
            text="字典测试",
            metadata={},
            start_offset=10,
            end_offset=50
        )
        result = chunk.to_dict()
        assert isinstance(result, dict)
        assert result["id"] == "chunk_002"
        assert result["text"] == "字典测试"
        assert result["start_offset"] == 10
        assert result["end_offset"] == 50

    def test_chunk_to_json(self):
        """测试 Chunk 序列化为 JSON 字符串。"""
        chunk = Chunk(id="chunk_003", text="JSON 块", metadata={})
        json_str = chunk.to_json()
        parsed = json.loads(json_str)
        assert parsed["id"] == "chunk_003"
        assert parsed["text"] == "JSON 块"

    def test_chunk_from_dict(self):
        """测试从字典反序列化 Chunk。"""
        data = {
            "id": "chunk_004",
            "text": "从字典来",
            "metadata": {"section": "intro"},
            "start_offset": 0,
            "end_offset": 200
        }
        chunk = Chunk.from_dict(data)
        assert chunk.id == "chunk_004"
        assert chunk.text == "从字典来"
        assert chunk.metadata == {"section": "intro"}
        assert chunk.start_offset == 0
        assert chunk.end_offset == 200

    def test_chunk_from_json(self):
        """测试从 JSON 字符串反序列化 Chunk。"""
        json_str = '{"id": "chunk_005", "text": "从 JSON 来", "metadata": {}, "start_offset": 5, "end_offset": 25}'
        chunk = Chunk.from_json(json_str)
        assert chunk.id == "chunk_005"
        assert chunk.start_offset == 5

    def test_chunk_generate_id(self):
        """测试使用源路径生成 Chunk ID。"""
        chunk1 = Chunk(id="", text="相同文本", metadata={})
        chunk2 = Chunk(id="", text="相同文本", metadata={})
        assert chunk1.generate_id() == chunk2.generate_id()

        chunk3 = Chunk(id="", text="相同文本", metadata={})
        id_with_source = chunk3.generate_id(source_path="/path/to/doc.pdf")
        assert id_with_source.startswith("chunk_")
        assert id_with_source != chunk3.generate_id()

    def test_chunk_default_offsets(self):
        """测试 Chunk 默认为零偏移。"""
        chunk = Chunk(id="chunk_006", text="默认偏移")
        assert chunk.start_offset == 0
        assert chunk.end_offset == 0

    def test_chunk_field_stability(self):
        """测试 Chunk 具有稳定的字段结构。"""
        chunk = Chunk(id="chunk_007", text="字段稳定性")
        result = chunk.to_dict()
        assert set(result.keys()) == {"id", "text", "metadata", "start_offset", "end_offset"}


class TestRecord:
    """Record 模型的测试。"""

    def test_create_record(self):
        """测试使用必需字段创建 Record。"""
        record = Record(
            chunk_id="chunk_001",
            collection="test_collection",
            dense_vector=[0.1, 0.2, 0.3],
            sparse_vector={"term": 0.5},
            metadata={"title": "测试"}
        )
        assert record.chunk_id == "chunk_001"
        assert record.collection == "test_collection"
        assert record.dense_vector == [0.1, 0.2, 0.3]
        assert record.sparse_vector == {"term": 0.5}
        assert record.metadata == {"title": "测试"}

    def test_record_to_dict(self):
        """测试 Record 序列化为字典。"""
        record = Record(
            chunk_id="chunk_002",
            collection="docs",
            dense_vector=[0.5, 0.5]
        )
        result = record.to_dict()
        assert isinstance(result, dict)
        assert result["chunk_id"] == "chunk_002"
        assert result["collection"] == "docs"
        assert result["dense_vector"] == [0.5, 0.5]

    def test_record_to_json(self):
        """测试 Record 序列化为 JSON 字符串。"""
        record = Record(
            chunk_id="chunk_003",
            collection="test"
        )
        json_str = record.to_json()
        parsed = json.loads(json_str)
        assert parsed["chunk_id"] == "chunk_003"

    def test_record_from_dict(self):
        """测试从字典反序列化 Record。"""
        data = {
            "chunk_id": "chunk_004",
            "collection": "knowledge",
            "dense_vector": [0.1, 0.2],
            "sparse_vector": {"ai": 0.8},
            "metadata": {"source": "paper"}
        }
        record = Record.from_dict(data)
        assert record.chunk_id == "chunk_004"
        assert record.sparse_vector == {"ai": 0.8}

    def test_record_from_json(self):
        """测试从 JSON 字符串反序列化 Record。"""
        json_str = '{"chunk_id": "chunk_005", "collection": "base", "metadata": {}}'
        record = Record.from_json(json_str)
        assert record.chunk_id == "chunk_005"
        assert record.collection == "base"

    def test_record_default_vectors(self):
        """测试 Record 向量默认为 None。"""
        record = Record(
            chunk_id="chunk_006",
            collection="default_test"
        )
        assert record.dense_vector is None
        assert record.sparse_vector is None

    def test_record_field_stability(self):
        """测试 Record 具有稳定的字段结构。"""
        record = Record(chunk_id="chunk_007", collection="stable")
        result = record.to_dict()
        expected_keys = {"chunk_id", "collection", "dense_vector", "sparse_vector", "metadata"}
        assert set(result.keys()) == expected_keys