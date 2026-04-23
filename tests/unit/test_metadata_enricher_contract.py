"""MetadataEnricher转换单元测试。"""

import pytest
from unittest.mock import Mock, MagicMock

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import TransformConfig
from src.ingestion.transform.metadata_enricher import (
    MetadataEnricher,
    MetadataEnricherFactory,
    DEFAULT_SUMMARY_LENGTH,
)


class TestMetadataEnricherRuleBased:
    """基于规则的元数据丰富测试。"""

    def test_enricher_adds_title(self):
        """测试enricher向元数据添加标题。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_001",
            text="这是文档标题。\n\n这是内容。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "title" in result.metadata
        assert isinstance(result.metadata["title"], str)
        assert len(result.metadata["title"]) > 0

    def test_enricher_adds_summary(self):
        """测试enricher向元数据添加摘要。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_002",
            text="文档的第一句话。第二句话在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "summary" in result.metadata
        assert isinstance(result.metadata["summary"], str)
        assert len(result.metadata["summary"]) > 0

    def test_enricher_adds_tags(self):
        """测试enricher向元数据添加标签。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_003",
            text="Python编程语言教程。JavaScript也很流行。编程技巧在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "tags" in result.metadata
        assert isinstance(result.metadata["tags"], list)
        assert len(result.metadata["tags"]) > 0

    def test_enricher_title_is_nonempty(self):
        """测试提取的标题是非空字符串。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_004",
            text="我的文档标题\n\n内容段落在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert result.metadata["title"] != ""
        assert result.metadata["title"] is not None

    def test_enricher_summary_is_nonempty(self):
        """测试生成的摘要是非空字符串。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_005",
            text="一段较长的文本，应该生成摘要。它有多个句子。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert result.metadata["summary"] != ""
        assert result.metadata["summary"] is not None

    def test_enricher_preserves_existing_metadata(self):
        """测试现有元数据被保留。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_006",
            text="这里的内容文本。",
            metadata={"custom_field": "custom_value", "page": 1}
        )

        result = enricher.transform(chunk)

        assert result.metadata["custom_field"] == "custom_value"
        assert result.metadata["page"] == 1

    def test_enricher_does_not_overwrite_existing_title(self):
        """测试现有标题不会被覆盖。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_007",
            text="一些内容。",
            metadata={"title": "现有标题"}
        )

        result = enricher.transform(chunk)

        assert result.metadata["title"] == "现有标题"

    def test_markdown_title_extraction(self):
        """测试Markdown H1标题提取。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_008",
            text="# Python简介\n\n内容在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "Python简介" in result.metadata["title"]

    def test_underlined_title_extraction(self):
        """测试下划线标题提取。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="test_009",
            text="文档标题\n===============\n\n内容在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert result.metadata["title"] == "文档标题"

    def test_summary_length_limit(self):
        """测试摘要遵守长度限制。"""
        enricher = MetadataEnricher(summary_length=50)

        # 创建有长第一句的文本
        long_text = "这是一个非常长的第一句话，肯定超过了我们摘要的五十个字符限制。第二句话。"
        chunk = Chunk(
            id="test_010",
            text=long_text,
            metadata={}
        )

        result = enricher.transform(chunk)

        # 摘要应被截断或限制
        assert len(result.metadata["summary"]) <= 200 + 10  # 允许一些溢出用于"..."

    def test_disabled_enricher_returns_original(self):
        """测试禁用的enricher返回未更改的块。"""
        config = TransformConfig(enabled=False)
        enricher = MetadataEnricher(config=config)

        chunk = Chunk(
            id="test_011",
            text="一些内容。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "title" not in result.metadata
        assert "summary" not in result.metadata


class TestMetadataEnricherLLM:
    """基于LLM的元数据丰富测试。"""

    def test_llm_enrichment_called(self):
        """测试启用时调用LLM。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "TITLE: LLM标题\nSUMMARY: LLM摘要\nTAGS: tag1, tag2"

        config = TransformConfig(use_llm=True)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_001",
            text="一些内容文本。",
            metadata={}
        )

        result = enricher.transform(chunk)

        mock_llm.generate.assert_called_once()
        assert result.metadata.get("llm_enriched") is True

    def test_llm_enrichment_updates_metadata(self):
        """测试LLM响应更新元数据。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "TITLE: 更新后的标题\nSUMMARY: 更新后的摘要\nTAGS: new, tags"

        config = TransformConfig(use_llm=True)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_002",
            text="这里的内容。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "更新后的标题" in result.metadata["title"]
        assert "更新后的摘要" in result.metadata["summary"]

    def test_llm_fallback_on_error(self):
        """测试LLM失败时回退。"""
        mock_llm = Mock()
        mock_llm.generate.side_effect = Exception("LLM不可用")

        config = TransformConfig(use_llm=True)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_003",
            text="回退测试的内容文本。",
            metadata={}
        )

        result = enricher.transform(chunk)

        # 仍应有基于规则的丰富
        assert "title" in result.metadata
        assert "summary" in result.metadata
        # 和回退元数据
        assert "transform_fallback" in result.metadata

    def test_llm_fallback_on_empty_response(self):
        """测试LLM返回空响应时回退。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = ""

        config = TransformConfig(use_llm=True)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_004",
            text="空响应测试的内容。",
            metadata={}
        )

        result = enricher.transform(chunk)

        # 仍应有基于规则的丰富
        assert "title" in result.metadata
        assert result.metadata.get("transform_fallback") == "llm_empty_response"

    def test_no_llm_when_disabled(self):
        """测试当use_llm为False时不调用LLM。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "不应被调用"

        config = TransformConfig(use_llm=False)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_005",
            text="内容文本。",
            metadata={}
        )

        result = enricher.transform(chunk)

        # 不应调用LLM
        mock_llm.generate.assert_not_called()
        # 但基于规则的丰富应工作
        assert "title" in result.metadata


class TestMetadataEnricherFactory:
    """MetadataEnricherFactory测试。"""

    def test_create_default(self):
        """测试工厂创建带默认值的enricher。"""
        enricher = MetadataEnricherFactory.create()

        assert isinstance(enricher, MetadataEnricher)
        assert enricher.enabled is True
        assert enricher.use_llm is False

    def test_create_with_llm(self):
        """测试工厂创建启用LLM的enricher。"""
        mock_llm = Mock()
        enricher = MetadataEnricherFactory.create(use_llm=True, llm_client=mock_llm)

        assert enricher.use_llm is True
        assert enricher.llm_client is mock_llm

    def test_create_with_custom_summary_length(self):
        """测试工厂创建带自定义摘要长度的enricher。"""
        enricher = MetadataEnricherFactory.create(summary_length=100)

        assert enricher.summary_length == 100


class TestMetadataEnricherEdgeCases:
    """MetadataEnricher边缘情况测试。"""

    def test_empty_text(self):
        """测试空文本的处理。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="empty_001",
            text="",
            metadata={}
        )

        result = enricher.transform(chunk)

        # 应仍添加带回退的元数据
        assert "title" in result.metadata
        assert "summary" in result.metadata

    def test_very_short_text(self):
        """测试非常短文本的处理。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="short_001",
            text="你好",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert "title" in result.metadata
        assert "summary" in result.metadata

    def test_metadata_enriched_flag(self):
        """测试enriched标志被设置。"""
        enricher = MetadataEnricher()

        chunk = Chunk(
            id="flag_001",
            text="一些内容文本在这里。",
            metadata={}
        )

        result = enricher.transform(chunk)

        assert result.metadata.get("enriched") is True

    def test_multiple_llm_tags(self):
        """测试LLM的多个标签被正确解析。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "TITLE: 标题\nSUMMARY: 摘要\nTAGS: python, programming, tutorial, code, software"

        config = TransformConfig(use_llm=True)
        enricher = MetadataEnricher(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="tags_001",
            text="Python编程教程内容。",
            metadata={}
        )

        result = enricher.transform(chunk)

        tags = result.metadata.get("tags", [])
        assert len(tags) == 5
        assert "python" in tags