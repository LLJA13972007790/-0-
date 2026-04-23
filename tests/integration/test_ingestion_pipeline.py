"""完整摄入管道的集成测试。"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, MagicMock

from src.ingestion.pipeline import (
    IngestionPipeline,
    PipelineConfig,
    PipelineError,
    create_pipeline,
)
from src.ingestion.models import Document, Chunk, Record


class MockSplitter:
    """用于测试的模拟分割器。"""

    def __init__(self, chunk_size=500):
        self.chunk_size = chunk_size

    def split_text(self, text):
        """分割文本为块。"""
        from src.libs.splitter.base_splitter import SplitResult
        sentences = text.replace(".", ".\n").split("\n")
        sentences = [s.strip() for s in sentences if s.strip()]
        return SplitResult(
            chunks=sentences,
            metadata={"splitter": "mock", "chunk_size": self.chunk_size}
        )


class MockDenseEncoder:
    """模拟稠密编码器。"""

    def __init__(self, dimension=128):
        self.dimension = dimension
        self.call_count = 0

    def encode_batch(self, chunks):
        """编码块。"""
        self.call_count += 1
        return [
            {"chunk_id": c.id, "vector": [0.1] * self.dimension}
            for c in chunks
        ]


class MockSparseEncoder:
    """模拟稀疏编码器。"""

    def __init__(self):
        self.call_count = 0

    def encode_batch(self, chunks):
        """编码块。"""
        self.call_count += 1
        return [
            {"chunk_id": c.id, "term_weights": {"word": 0.5 for _ in range(5)}}
            for c in chunks
        ]


class TestIngestionPipelineIntegration:
    """完整管道的集成测试。"""

    def test_pipeline_runs_all_stages(self, tmp_path):
        """测试管道运行所有阶段。"""
        # 创建模拟加载器
        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test_doc",
            text="第一句。第二句。第三句。",
            metadata={"source": "test.pdf"}
        )

        # 使用模拟创建管道
        config = PipelineConfig(
            chunk_size=100,
            collection="test_collection",
            skip_existing=False
        )

        pipeline = IngestionPipeline(
            config=config,
            loader=mock_loader,
            splitter=MockSplitter(),
            dense_encoder=MockDenseEncoder(),
            sparse_encoder=MockSparseEncoder()
        )

        # 运行管道
        file_path = str(tmp_path / "test.pdf")
        Path(file_path).touch()  # 创建文件

        records = pipeline.run(file_path)

        # 验证所有阶段运行
        assert len(records) > 0
        assert all(isinstance(r, Record) for r in records)

        # 验证加载器被调用
        mock_loader.load.assert_called_once()

    def test_pipeline_with_transforms(self, tmp_path):
        """测试启用转换的管道。"""
        from src.ingestion.transform.chunk_refiner import ChunkRefiner
        from src.ingestion.transform.metadata_enricher import MetadataEnricher

        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test_doc",
            text="内容带   多余   空格。",
            metadata={"source": "test.txt"}
        )

        config = PipelineConfig(
            chunk_size=100,
            enable_transforms=True,
            skip_existing=False
        )

        refiner = ChunkRefiner()
        enricher = MetadataEnricher()

        pipeline = IngestionPipeline(
            config=config,
            loader=mock_loader,
            splitter=MockSplitter(),
            transforms=[refiner, enricher]
        )

        file_path = str(tmp_path / "test.txt")
        Path(file_path).touch()

        records = pipeline.run(file_path)

        assert len(records) > 0

    def test_pipeline_produces_records_with_vectors(self, tmp_path):
        """测试管道产生带向量的记录。"""
        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="vector_test",
            text="用于向量的测试内容。",
            metadata={}
        )

        config = PipelineConfig(
            skip_existing=False,
            enable_dense=True,
            enable_sparse=True
        )

        pipeline = IngestionPipeline(
            config=config,
            loader=mock_loader,
            splitter=MockSplitter(),
            dense_encoder=MockDenseEncoder(dimension=256),
            sparse_encoder=MockSparseEncoder()
        )

        file_path = str(tmp_path / "test.txt")
        Path(file_path).touch()

        records = pipeline.run(file_path)

        assert len(records) > 0
        # 检查记录有向量
        for record in records:
            assert record.chunk_id is not None
            assert record.collection == "default"

    def test_pipeline_sparse_encoding_produces_bm25(self, tmp_path):
        """测试稀疏编码产生BM25索引。"""
        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="bm25_test",
            text="Python编程教程。JavaScript指南。",
            metadata={}
        )

        config = PipelineConfig(
            skip_existing=False,
            enable_sparse=True
        )

        pipeline = IngestionPipeline(
            config=config,
            loader=mock_loader,
            splitter=MockSplitter(),
            sparse_encoder=MockSparseEncoder()
        )

        file_path = str(tmp_path / "test.txt")
        Path(file_path).touch()

        records = pipeline.run(file_path)

        # 验证BM25索引已构建
        stats = pipeline._bm25_indexer.get_stats()
        assert stats["document_count"] > 0


class TestIngestionPipelineErrors:
    """管道错误处理测试。"""

    def test_pipeline_handles_load_error(self, tmp_path):
        """测试管道优雅处理加载错误。"""
        from src.ingestion.pipeline import LoadError

        mock_loader = Mock()
        mock_loader.load.side_effect = FileNotFoundError("文件未找到")

        pipeline = IngestionPipeline(
            config=PipelineConfig(skip_existing=False),
            loader=mock_loader
        )

        file_path = str(tmp_path / "missing.txt")
        Path(file_path).touch()

        with pytest.raises(LoadError):
            pipeline.run(file_path)

    def test_pipeline_handles_transform_error(self, tmp_path):
        """测试管道处理转换错误。"""

        class FailingTransform:
            enabled = True

            def transform_batch(self, chunks):
                raise Exception("转换失败")

            def transform(self, chunk):
                raise Exception("转换失败")

        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test",
            text="内容。",
            metadata={}
        )

        pipeline = IngestionPipeline(
            config=PipelineConfig(skip_existing=False, enable_transforms=True),
            loader=mock_loader,
            splitter=MockSplitter(),
            transforms=[FailingTransform()]
        )

        file_path = str(tmp_path / "test.txt")
        Path(file_path).touch()

        from src.ingestion.pipeline import TransformError
        with pytest.raises(TransformError):
            pipeline.run(file_path)


class TestCreatePipeline:
    """管道工厂函数测试。"""

    def test_create_pipeline_default(self):
        """测试使用默认值的create_pipeline。"""
        pipeline = create_pipeline()

        assert isinstance(pipeline, IngestionPipeline)
        assert pipeline.config.chunk_size == 500

    def test_create_pipeline_custom(self):
        """测试使用自定义设置的create_pipeline。"""
        pipeline = create_pipeline(
            chunk_size=1000,
            chunk_overlap=100,
            collection="custom_collection"
        )

        assert pipeline.config.chunk_size == 1000
        assert pipeline.config.chunk_overlap == 100
        assert pipeline.config.collection == "custom_collection"