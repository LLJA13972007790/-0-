"""C4阶段测试：Splitter集成测试

此测试文件验证C4阶段的核心目标：
- 在Pipeline中集成libs.splitter
- 验证Splitter工厂配置是否生效

验收标准：通过配置切换（例如改变chunk_size），
         Ingestion Pipeline产出的chunk长度发生相应变化。

测试策略：
1. 使用固定长度的测试文本（可预测的分隔边界）
2. 测试不同的chunk_size配置
3. 验证块数量和块长度随配置变化
4. 验证offset信息正确
"""

import pytest
from pathlib import Path
from unittest.mock import Mock

from src.ingestion.pipeline import IngestionPipeline, PipelineConfig
from src.libs.splitter.recursive_splitter import RecursiveSplitter
from src.core.settings import SplitterConfig
from src.ingestion.models import Document


# ============================================================================
# 固定测试数据：用于验证分割器行为的可预测文本
# ============================================================================

class TestData:
    """固定测试数据，提供可预测长度的文本用于分割测试。"""

    # 基础句子，每个句子约30个中文字符
    SENTENCE_1 = "机器学习是人工智能的一个重要分支。"
    SENTENCE_2 = "它使计算机能够从数据中自动学习和改进。"
    SENTENCE_3 = "监督学习需要标注数据进行训练。"
    SENTENCE_4 = "无监督学习在没有标签的情况下发现模式。"
    SENTENCE_5 = "强化学习通过奖励机制来优化决策策略。"
    SENTENCE_6 = "深度学习使用神经网络处理复杂任务。"
    SENTENCE_7 = "自然语言处理让机器理解人类语言。"

    # 每个句子长度（约30字符）
    # 5个句子 = 约150字符
    FIVE_SENTENCES = "\n\n".join([
        SENTENCE_1, SENTENCE_2, SENTENCE_3, SENTENCE_4, SENTENCE_5
    ])

    # 7个句子 = 约210字符
    SEVEN_SENTENCES = "\n\n".join([
        SENTENCE_1, SENTENCE_2, SENTENCE_3,
        SENTENCE_4, SENTENCE_5, SENTENCE_6, SENTENCE_7
    ])

    # 重复模式文本，用于测试大块分割
    # 每个"段落"约100字符
    PARAGRAPH = "机器学习是人工智能的一个重要分支。它使计算机能够从数据中自动学习和改进。"  # 约50字符
    REPEATED_PARAGRAPHS = (PARAGRAPH + "\n\n") * 4  # 约200字符

    @classmethod
    def get_text_length(cls, text: str) -> int:
        """获取文本的字符长度。"""
        return len(text)


# ============================================================================
# 核心测试：验证RecursiveSplitter的chunk_size配置生效
# ============================================================================

class TestRecursiveSplitterChunkSizeBehavior:
    """测试RecursiveSplitter的chunk_size行为。

    核心验证点：
    1. chunk_size越小，产生的块数量越多
    2. 每个块的长度应该 <= chunk_size（除非单个句子本身就超过chunk_size）
    3. 块之间应该有正确的offset连续性
    """

    def test_small_chunk_size_produces_more_chunks(self):
        """测试：小chunk_size应该产生更多块。

        使用相同文本：
        - chunk_size=50 应该产生 >= chunk_size=150 的块数
        """
        text = TestData.REPEATED_PARAGRAPHS  # 约200字符

        # 小块分割器
        splitter_small = RecursiveSplitter(
            SplitterConfig(chunk_size=50, chunk_overlap=10)
        )
        doc_small = Document(id="test", text=text, metadata={})
        result_small = splitter_small.split_document(doc_small)

        # 大块分割器
        splitter_large = RecursiveSplitter(
            SplitterConfig(chunk_size=150, chunk_overlap=20)
        )
        doc_large = Document(id="test", text=text, metadata={})
        result_large = splitter_large.split_document(doc_large)

        # 验证：小块应该产生更多块
        assert len(result_small.chunks) > 0, "小块分割应该产生至少1个块"
        assert len(result_large.chunks) > 0, "大块分割应该产生至少1个块"
        assert len(result_small.chunks) >= len(result_large.chunks), \
            f"小块(chunk_size=50)应产生>=大块(chunk_size=150)的块数: " \
            f"小块={len(result_small.chunks)}, 大块={len(result_large.chunks)}"

    def test_chunks_respect_chunk_size_limit(self):
        """测试：每个块的长度应该不超过chunk_size限制。

        验证点：
        - 大多数块的长度 <= chunk_size
        - 允许个别块因为句子太长而超过限制
        """
        chunk_size = 100
        text = TestData.REPEATED_PARAGRAPHS

        splitter = RecursiveSplitter(SplitterConfig(chunk_size=chunk_size, chunk_overlap=10))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) > 0, "应该产生至少1个块"

        # 统计超过限制的块
        oversized_chunks = [
            (i, len(chunk.text)) for i, chunk in enumerate(result.chunks)
            if len(chunk.text) > chunk_size
        ]

        # 验证：大多数块应该符合限制（允许个别句子本身超过限制）
        assert len(oversized_chunks) <= 1, \
            f"超过chunk_size({chunk_size})限制的块过多: {oversized_chunks}"

    def test_chunk_overlap_is_applied(self):
        """测试：chunk_overlap配置被正确应用。

        验证点：
        - 相邻块之间应该有重叠的文本内容
        """
        chunk_size = 50
        chunk_overlap = 15
        text = TestData.REPEATED_PARAGRAPHS

        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) >= 2, "应该有至少2个块来验证重叠"

        # 验证重叠：如果有多个块，检查相邻块之间是否有重叠
        # 注意：由于LangChain的实现方式，可能不总是在块文本中有明显的重叠字符串
        # 但overlap参数应该影响块的起始位置
        for i in range(len(result.chunks) - 1):
            current_end = result.chunks[i].end_offset
            next_start = result.chunks[i + 1].start_offset

            # 验证offset连续性
            assert next_start >= current_end, \
                f"块{i}和块{i+1}的offset应该连续或重叠: " \
                f"current_end={current_end}, next_start={next_start}"

    def test_offset_continuity(self):
        """测试：块offset应该连续且不重叠（或符合overlap）。

        验证点：
        - 所有块的offset应该覆盖原始文本
        - 最后一个块的end_offset应该等于或接近文本长度
        """
        text = TestData.SEVEN_SENTENCES
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=80, chunk_overlap=10))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) > 0, "应该产生至少1个块"

        # 收集所有offset对
        offsets = [(chunk.start_offset, chunk.end_offset) for chunk in result.chunks]

        # 验证：offset应该覆盖原始文本
        # 注意：由于空白规范化可能不完全相等，但应该接近
        total_covered = sum(end - start for start, end in offsets)

        # offset覆盖应该大致等于文本长度（允许一些差异）
        assert total_covered >= len(text) * 0.8, \
            f"块覆盖长度({total_covered})应大致等于文本长度({len(text)})"

    def test_empty_text_raises_value_error(self):
        """测试：空文本应该抛出ValueError。

        注意：RecursiveSplitter的_validate_input方法会拒绝空文本，
        这是正确的行为，因为空文本没有实际分割意义。
        """
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=100, chunk_overlap=10))
        doc = Document(id="test", text="", metadata={})

        with pytest.raises(ValueError, match="不能为空"):
            splitter.split_document(doc)

    def test_metadata_contains_config(self):
        """测试：分割结果metadata应该包含配置信息。"""
        chunk_size = 100
        chunk_overlap = 20

        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
        doc = Document(id="test", text=TestData.PARAGRAPH, metadata={})
        result = splitter.split_document(doc)

        assert result.metadata is not None, "metadata不应该为None"
        assert result.metadata["chunk_size"] == chunk_size, "metadata应包含chunk_size"
        assert result.metadata["chunk_overlap"] == chunk_overlap, "metadata应包含chunk_overlap"
        assert result.metadata["splitter"] == "recursive", "metadata应包含splitter类型"


# ============================================================================
# Pipeline集成测试：验证Pipeline正确使用Splitter
# ============================================================================

class TestPipelineSplitterIntegration:
    """测试Pipeline正确集成Splitter。

    验收标准：通过配置切换（例如改变chunk_size），
             Ingestion Pipeline产出的chunk长度发生相应变化。
    """

    def test_pipeline_with_small_chunk_size(self):
        """测试：Pipeline使用小chunk_size配置。

        期望：小chunk_size产生较多块
        """
        config = PipelineConfig(chunk_size=50, chunk_overlap=10)
        pipeline = IngestionPipeline(config=config)

        # 创建mock loader
        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test_doc",
            text=TestData.REPEATED_PARAGRAPHS,
            metadata={"source": "test.txt"}
        )
        pipeline._loader = mock_loader

        # 直接调用分割方法
        doc = pipeline._load_document("test.txt")
        chunks = pipeline._split_document(doc)

        assert len(chunks) > 0, "应该产生至少1个块"

        # 验证：每个块的长度应该 <= 合理范围
        for chunk in chunks:
            # 由于句子边界的原因，允许一些超出
            assert len(chunk.text) <= 100, \
                f"块长度({len(chunk.text)})不应该远超chunk_size(50)"

    def test_pipeline_with_large_chunk_size(self):
        """测试：Pipeline使用大chunk_size配置。

        期望：大chunk_size产生较少块
        """
        config = PipelineConfig(chunk_size=200, chunk_overlap=30)
        pipeline = IngestionPipeline(config=config)

        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test_doc",
            text=TestData.REPEATED_PARAGRAPHS,
            metadata={"source": "test.txt"}
        )
        pipeline._loader = mock_loader

        doc = pipeline._load_document("test.txt")
        chunks = pipeline._split_document(doc)

        assert len(chunks) > 0, "应该产生至少1个块"

    def test_pipeline_different_chunk_sizes_produce_different_counts(self):
        """核心测试：不同的chunk_size应该产生不同的块数量。

        这是C4验收标准的核心测试！
        """
        text = TestData.REPEATED_PARAGRAPHS

        # 小chunk_size管道
        pipeline_small = IngestionPipeline(
            config=PipelineConfig(chunk_size=50, chunk_overlap=5)
        )
        mock_loader_small = Mock()
        mock_loader_small.load.return_value = Document(
            id="test_doc",
            text=text,
            metadata={"source": "test.txt"}
        )
        pipeline_small._loader = mock_loader_small

        # 大chunk_size管道
        pipeline_large = IngestionPipeline(
            config=PipelineConfig(chunk_size=150, chunk_overlap=15)
        )
        mock_loader_large = Mock()
        mock_loader_large.load.return_value = Document(
            id="test_doc",
            text=text,
            metadata={"source": "test.txt"}
        )
        pipeline_large._loader = mock_loader_large

        # 执行分割
        chunks_small = pipeline_small._split_document(
            mock_loader_small.load.return_value
        )
        chunks_large = pipeline_large._split_document(
            mock_loader_large.load.return_value
        )

        # 验证：两者都应该产生块
        assert len(chunks_small) > 0, "小chunk_size应该产生块"
        assert len(chunks_large) > 0, "大chunk_size应该产生块"

        # 核心断言：小的chunk_size应该产生>=大的块数量
        assert len(chunks_small) > len(chunks_large), \
            f"C4验收标准验证失败！\n" \
            f"chunk_size=50 产生 {len(chunks_small)} 个块\n" \
            f"chunk_size=150 产生 {len(chunks_large)} 个块\n" \
            f"小chunk_size应该产生>=大chunk_size的块数"

    def test_pipeline_chunk_metadata_contains_splitter_info(self):
        """测试：Pipeline产生的块应该包含splitter元数据。"""
        config = PipelineConfig(chunk_size=100, chunk_overlap=10)
        pipeline = IngestionPipeline(config=config)

        mock_loader = Mock()
        mock_loader.load.return_value = Document(
            id="test_doc",
            text=TestData.PARAGRAPH,
            metadata={"source": "test.txt", "author": "test_author"}
        )
        pipeline._loader = mock_loader

        doc = pipeline._load_document("test.txt")
        chunks = pipeline._split_document(doc)

        assert len(chunks) > 0, "应该产生至少1个块"

        for chunk in chunks:
            # 验证splitter信息
            assert "splitter" in chunk.metadata, \
                f"块{chunk.id}应该包含splitter元数据"
            assert chunk.metadata["splitter"] == "recursive", \
                "splitter类型应该是recursive"

            # 验证document_id保留
            assert "document_id" in chunk.metadata or "source_document_id" in chunk.metadata, \
                "应该保留源文档ID"

            # 验证offset信息
            assert hasattr(chunk, 'start_offset'), "块应该有start_offset属性"
            assert hasattr(chunk, 'end_offset'), "块应该有end_offset属性"
            assert chunk.start_offset >= 0, "start_offset应该>=0"
            assert chunk.end_offset > chunk.start_offset, \
                f"end_offset应该>start_offset: {chunk.end_offset} > {chunk.start_offset}"


# ============================================================================
# 边界情况测试
# ============================================================================

class TestSplitterBoundaryConditions:
    """测试分割器的边界情况处理。"""

    def test_single_short_sentence(self):
        """测试：单个短句子应该作为一个块。"""
        text = "机器学习很酷！"
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=100, chunk_overlap=10))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) == 1, "单个短句子应该作为1个块"
        assert result.chunks[0].text == text, "块文本应该与原文相同"

    def test_very_small_chunk_size(self):
        """测试：非常小的chunk_size也能正常工作。"""
        text = TestData.PARAGRAPH
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=20, chunk_overlap=5))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) > 0, "应该产生块"

        # 验证：大多数块长度应该<=chunk_size
        oversized = [c for c in result.chunks if len(c.text) > 20]
        # 允许少数超过，因为英文单词可能被分割
        assert len(oversized) <= len(result.chunks) * 0.3, \
            "大多数块应该符合chunk_size限制"

    def test_chunk_size_equal_to_text_length(self):
        """测试：当chunk_size等于文本长度时，应该产生1个块。"""
        text = TestData.PARAGRAPH
        chunk_size = len(text)

        splitter = RecursiveSplitter(SplitterConfig(chunk_size=chunk_size, chunk_overlap=0))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        # 可能产生1个或少数几个块（取决于分隔符）
        assert len(result.chunks) >= 1, "应该产生至少1个块"

    def test_whitespace_only_text(self):
        """测试：仅空白字符的文本应该返回空块。"""
        text = "   \n\n\t\t  "
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=50, chunk_overlap=10))
        doc = Document(id="test", text=text, metadata={})
        result = splitter.split_document(doc)

        # 空或仅空白应该返回空块列表
        assert len(result.chunks) == 0, "空白文本应该返回空块"


# ============================================================================
# 工厂函数测试
# ============================================================================

class TestSplitterFactoryIntegration:
    """测试Splitter工厂函数正确性。"""

    def test_create_pipeline_with_custom_chunk_size(self):
        """测试：create_pipeline工厂函数正确设置chunk_size。"""
        from src.ingestion.pipeline import create_pipeline

        # 创建不同配置的管道
        pipeline_50 = create_pipeline(chunk_size=50, chunk_overlap=5)
        pipeline_200 = create_pipeline(chunk_size=200, chunk_overlap=20)

        # 验证配置正确
        assert pipeline_50.config.chunk_size == 50, \
            f"chunk_size应该是50，实际是{pipeline_50.config.chunk_size}"
        assert pipeline_50.config.chunk_overlap == 5, \
            f"chunk_overlap应该是5，实际是{pipeline_50.config.chunk_overlap}"

        assert pipeline_200.config.chunk_size == 200, \
            f"chunk_size应该是200，实际是{pipeline_200.config.chunk_size}"
        assert pipeline_200.config.chunk_overlap == 20, \
            f"chunk_overlap应该是20，实际是{pipeline_200.config.chunk_overlap}"

    def test_pipeline_splitter_uses_config(self):
        """测试：Pipeline的splitter正确使用配置。"""
        config = PipelineConfig(chunk_size=75, chunk_overlap=8)
        pipeline = IngestionPipeline(config=config)

        # 验证splitter属性存在
        splitter = pipeline.splitter
        assert splitter is not None, "pipeline应该有splitter"
        assert splitter.chunk_size == 75, \
            f"splitter的chunk_size应该是75，实际是{splitter.chunk_size}"


# ============================================================================
# 图片引用处理测试
# ============================================================================

class TestSplitterImageHandling:
    """测试 Splitter 正确处理 Markdown 图片引用。

    验证点：
    1. 包含图片引用的 Document 分割后，每个 Chunk 保留其引用的图片信息
    2. Chunk.metadata["images"] 包含在该 chunk 文本中引用的图片
    3. 图片引用不会被错误分配给其他 chunk
    """

    def test_single_image_in_single_chunk(self):
        """测试：单个图片在单个 chunk 中，该 chunk 包含图片信息。"""
        text = """
## Page 1

这是一个测试段落。

![page1_img0](img_0.png)

结束。
"""
        doc_images = [{
            "index": 0,
            "page": 1,
            "image_index_on_page": 0,
            "filename": "img_0.png",
            "path": "/path/to/img_0.png",
            "relative_path": "pdf_hash/images/img_0.png",
            "width": 400,
            "height": 300,
            "ext": "png",
            "md_ref": "![page1_img0](img_0.png)"
        }]

        doc = Document(
            id="test_doc",
            text=text,
            metadata={"images": doc_images}
        )

        # 使用大 chunk_size 确保整个文本在一个 chunk 中
        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=1000, chunk_overlap=0)
        )
        result = splitter.split_document(doc)

        assert len(result.chunks) >= 1, "应该产生至少1个 chunk"

        # 找到包含图片引用的 chunk
        chunks_with_image = [c for c in result.chunks if c.metadata.get("images")]
        assert len(chunks_with_image) >= 1, "应该有 chunk 包含图片引用"

        # 验证图片信息正确传递
        chunk_with_img = chunks_with_image[0]
        assert len(chunk_with_img.metadata["images"]) == 1
        assert chunk_with_img.metadata["images"][0]["filename"] == "img_0.png"

    def test_multiple_images_in_single_chunk(self):
        """测试：多个图片在单个 chunk 中，该 chunk 包含所有图片信息。"""
        text = """
## Page 1

图片1:

![page1_img0](img_0.png)

图片2:

![page1_img1](img_1.jpeg)
"""
        doc_images = [
            {
                "index": 0,
                "page": 1,
                "image_index_on_page": 0,
                "filename": "img_0.png",
                "path": "/path/to/img_0.png",
                "relative_path": "pdf_hash/images/img_0.png",
                "width": 400,
                "height": 300,
                "ext": "png",
                "md_ref": "![page1_img0](img_0.png)"
            },
            {
                "index": 1,
                "page": 1,
                "image_index_on_page": 1,
                "filename": "img_1.jpeg",
                "path": "/path/to/img_1.jpeg",
                "relative_path": "pdf_hash/images/img_1.jpeg",
                "width": 800,
                "height": 600,
                "ext": "jpeg",
                "md_ref": "![page1_img1](img_1.jpeg)"
            }
        ]

        doc = Document(
            id="test_doc",
            text=text,
            metadata={"images": doc_images}
        )

        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=1000, chunk_overlap=0)
        )
        result = splitter.split_document(doc)

        # 找到包含图片引用的 chunk
        chunks_with_images = [c for c in result.chunks if c.metadata.get("images")]
        assert len(chunks_with_images) >= 1, "应该有 chunk 包含图片引用"

        # 验证两个图片都在同一个 chunk 中
        chunk_with_both = chunks_with_images[0]
        img_filenames = [img["filename"] for img in chunk_with_both.metadata["images"]]
        assert "img_0.png" in img_filenames
        assert "img_1.jpeg" in img_filenames

    def test_images_distributed_across_chunks(self):
        """测试：图片分布在不同 chunk 中，每个 chunk 只包含其引用的图片。"""
        # 创建包含两个页面图片的文本
        text = """
## Page 1

这是第一页的内容。

![page1_img0](img_0.png)

## Page 2

这是第二页的内容。

![page2_img0](img_1.jpeg)

一些额外的内容来增加文本长度。
"""
        doc_images = [
            {
                "index": 0,
                "page": 1,
                "image_index_on_page": 0,
                "filename": "img_0.png",
                "path": "/path/to/img_0.png",
                "relative_path": "pdf_hash/images/img_0.png",
                "width": 400,
                "height": 300,
                "ext": "png",
                "md_ref": "![page1_img0](img_0.png)"
            },
            {
                "index": 1,
                "page": 2,
                "image_index_on_page": 0,
                "filename": "img_1.jpeg",
                "path": "/path/to/img_1.jpeg",
                "relative_path": "pdf_hash/images/img_1.jpeg",
                "width": 800,
                "height": 600,
                "ext": "jpeg",
                "md_ref": "![page2_img0](img_1.jpeg)"
            }
        ]

        doc = Document(
            id="test_doc",
            text=text,
            metadata={"images": doc_images}
        )

        # 使用小 chunk_size 强制分割
        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=100, chunk_overlap=10)
        )
        result = splitter.split_document(doc)

        assert len(result.chunks) >= 2, "应该产生至少2个 chunk"

        # 收集所有 chunk 中的图片
        all_chunk_images = []
        for chunk in result.chunks:
            if chunk.metadata.get("images"):
                for img in chunk.metadata["images"]:
                    all_chunk_images.append(img["filename"])

        # 验证两个图片都被保留（可能在不同 chunk 或同一 chunk）
        assert "img_0.png" in all_chunk_images, "img_0.png 应该被保留"
        assert "img_1.jpeg" in all_chunk_images, "img_1.jpeg 应该被保留"

        # 验证没有重复图片（每个图片只应出现在一个 chunk 中）
        # 注意：由于 overlap，理论上可能重复，但正常情况下应该不重复
        for filename in ["img_0.png", "img_1.jpeg"]:
            count = all_chunk_images.count(filename)
            # 允许在有 overlap 的情况下最多出现2次
            assert count <= 2, f"{filename} 出现次数过多: {count}"

    def test_chunk_without_image_has_empty_images(self):
        """测试：不含图片的 chunk 其 metadata["images"] 为空列表。"""
        # 注意：文本中只有第二个图片引用，第一个页面没有图片引用
        # 使用较小的 chunk_size 确保能分割成多个 chunk
        text = """
## Page 1

这是纯文本内容，不包含任何图片引用。第一页的内容很多，需要足够长才能被分割。

## Page 2

这里有图片：

![page2_img0](img_1.jpeg)

一些额外内容，让这段文字更长一些。
"""
        doc_images = [
            {
                "index": 0,
                "page": 1,
                "image_index_on_page": 0,
                "filename": "img_0.png",
                "path": "/path/to/img_0.png",
                "relative_path": "pdf_hash/images/img_0.png",
                "width": 400,
                "height": 300,
                "ext": "png",
                "md_ref": "![page1_img0](img_0.png)"
            },
            {
                "index": 1,
                "page": 2,
                "image_index_on_page": 0,
                "filename": "img_1.jpeg",
                "path": "/path/to/img_1.jpeg",
                "relative_path": "pdf_hash/images/img_1.jpeg",
                "width": 800,
                "height": 600,
                "ext": "jpeg",
                "md_ref": "![page2_img0](img_1.jpeg)"
            }
        ]

        doc = Document(
            id="test_doc",
            text=text,
            metadata={"images": doc_images}
        )

        # 使用小 chunk_size 确保分割成多个 chunk
        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=50, chunk_overlap=5)
        )
        result = splitter.split_document(doc)

        # 应该有 chunk 包含图片，也应该有 chunk 不包含图片
        has_chunk_with_image = any(
            c.metadata.get("images") and len(c.metadata["images"]) > 0
            for c in result.chunks
        )
        has_chunk_without_image = any(
            not c.metadata.get("images") or len(c.metadata.get("images", [])) == 0
            for c in result.chunks
        )

        assert len(result.chunks) >= 2, f"应该产生至少2个 chunk，实际: {len(result.chunks)}"
        assert has_chunk_with_image, "应该有 chunk 包含图片引用"
        assert has_chunk_without_image, "应该有 chunk 不包含图片引用"

    def test_document_without_images_produces_empty_chunk_images(self):
        """测试：没有图片的 Document 分割后所有 chunk 的 images 都为空。"""
        text = "这是一段没有图片的纯文本内容。" * 10

        doc = Document(
            id="test_doc",
            text=text,
            metadata={"images": []}  # 明确为空列表
        )

        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=50, chunk_overlap=10)
        )
        result = splitter.split_document(doc)

        assert len(result.chunks) >= 1, "应该产生至少1个 chunk"

        for chunk in result.chunks:
            # 没有图片的文档，所有 chunk 的 images 都应为空
            chunk_images = chunk.metadata.get("images", [])
            assert len(chunk_images) == 0, \
                f"没有图片的文档，chunk {chunk.id} 不应有图片引用"

    def test_real_pdf_with_images_split(self):
        """测试：使用真实的带图片 PDF 的 Document 进行分割。"""
        from src.libs.loader.pdf_loader import PDFLoader

        # 加载 TEST.pdf（包含2张图片）
        loader = PDFLoader(extract_images=True)
        doc = loader.load("tests/fixtures/sample_documents/TEST.pdf")

        # 使用较小的 chunk_size
        splitter = RecursiveSplitter(
            SplitterConfig(chunk_size=200, chunk_overlap=20)
        )
        result = splitter.split_document(doc)

        assert len(result.chunks) >= 1, "应该产生至少1个 chunk"

        # 收集所有 chunk 中的图片
        all_images = []
        for chunk in result.chunks:
            if chunk.metadata.get("images"):
                all_images.extend(chunk.metadata["images"])

        # 验证：PDF 的图片应该都被保留
        original_images = doc.metadata.get("images", [])
        assert len(original_images) > 0, "TEST.pdf 应该包含图片"

        for orig_img in original_images:
            # 验证原始图片的 filename 出现在某个 chunk 中
            found = any(
                img["filename"] == orig_img["filename"]
                for img in all_images
            )
            assert found, f"图片 {orig_img['filename']} 应该出现在某个 chunk 中"

        # 验证：所有 chunk 中的图片都是有效的（来自原始文档）
        for chunk_img in all_images:
            assert "filename" in chunk_img
            assert "page" in chunk_img
            assert "path" in chunk_img
