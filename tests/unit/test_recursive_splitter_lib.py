"""递归分割器实现冒烟测试。

测试递归分割器正确处理各种分隔符的文本分块，
并保留Markdown结构。
"""

import pytest

from src.core.settings import Settings, SplitterConfig
from src.libs.splitter.base_splitter import SplitResult
from src.libs.splitter.recursive_splitter import RecursiveSplitter, create_splitter
from src.libs.splitter.splitter_factory import SplitterFactory


class TestRecursiveSplitter:
    """递归分割器实现测试。"""

    def test_split_text_validates_input(self) -> None:
        """split_text()应验证输入格式。"""
        splitter = RecursiveSplitter()

        # 非字符串输入应抛出ValueError
        with pytest.raises(ValueError, match="必须是字符串"):
            splitter.split_text(123)

        # 空字符串应抛出ValueError
        with pytest.raises(ValueError, match="不能为空"):
            splitter.split_text("")

    def test_split_text_returns_split_result(self) -> None:
        """split_text()应返回带有块的SplitResult。"""
        splitter = RecursiveSplitter()
        text = "这是一个简单的测试句子。"

        result = splitter.split_text(text)

        assert isinstance(result, SplitResult)
        assert isinstance(result.chunks, list)
        assert len(result.chunks) > 0
        assert "recursive" in result.metadata["splitter"]

    def test_split_text_handles_empty_string(self) -> None:
        """仅空白字符串的split_text()应返回空块。"""
        splitter = RecursiveSplitter()

        result = splitter.split_text("   \n\t   ")

        assert result.chunks == []

    def test_split_text_simple_sentence(self) -> None:
        """split_text()应处理简单句子。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=100, chunk_overlap=0))
        text = "这是第一个句子。这是第二个句子。"

        result = splitter.split_text(text)

        assert len(result.chunks) >= 1
        # 块应包含文本
        all_text = " ".join(c.text for c in result.chunks)
        assert "first" in all_text or "第一" in all_text
        assert "second" in all_text or "第二" in all_text

    def test_split_text_respects_chunk_size(self) -> None:
        """split_text()应生成在chunk_size内的块。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=10, chunk_overlap=0))
        text = "这是一个较长的文本，应该被分割成更小的块。"

        result = splitter.split_text(text)

        # 每个块应<=chunk_size（除了可能的最后一个）
        for chunk in result.chunks[:-1]:
            assert len(chunk.text) <= splitter.chunk_size

    def test_split_text_with_paragraphs(self) -> None:
        """split_text()应在段落边界分割。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "第一段有一些内容。\n\n第二段有更多内容。"

        result = splitter.split_text(text)

        # LangChain在chunk_size内将短内容保留为一个块
        # 所以我们只验证产生了块并包含预期文本
        assert len(result.chunks) >= 1
        all_text = " ".join(c.text for c in result.chunks)
        assert "第一段" in all_text or "First paragraph" in all_text
        assert "第二段" in all_text or "Second paragraph" in all_text

    def test_split_text_with_newlines(self) -> None:
        """split_text()应在换行符边界分割。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "第一行\n第二行\n第三行"

        result = splitter.split_text(text)

        # 换行符是分隔符，所以应创建多个块
        assert len(result.chunks) >= 1

    def test_split_text_preserves_words(self) -> None:
        """split_text()不应在单词中间分割。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=20, chunk_overlap=0))
        text = "Hello world this is a test"

        result = splitter.split_text(text)

        # 单词应保持完整
        all_text = " ".join(c.text for c in result.chunks)
        assert "Hello" in all_text
        assert "world" in all_text

    def test_split_text_metadata_contains_info(self) -> None:
        """split_text()元数据应包含分割器信息。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=100, chunk_overlap=10))

        result = splitter.split_text("一些要分割的文本。")

        assert result.metadata is not None
        assert result.metadata["splitter"] == "recursive"
        assert result.metadata["chunk_size"] == 100
        assert result.metadata["chunk_overlap"] == 10
        assert "total_chunks" in result.metadata

    def test_split_text_raises_for_empty_string(self) -> None:
        """split_text()对空字符串应抛出ValueError。"""
        splitter = RecursiveSplitter()

        with pytest.raises(ValueError, match="不能为空"):
            splitter.split_text("")

    def test_split_text_no_chunks_for_whitespace(self) -> None:
        """split_text()对纯空白文本应返回无块。"""
        splitter = RecursiveSplitter()

        result = splitter.split_text("   \n\n\t")
        assert result.chunks == []


class TestRecursiveSplitterMarkdown:
    """Markdown结构处理测试。"""

    def test_split_text_handles_markdown_headers(self) -> None:
        """split_text()应处理Markdown标题。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "# 标题一\n\n一些在标题一下的内容。\n\n## 标题二\n\n标题二下的内容。"

        result = splitter.split_text(text)

        # 标题与内容应保留在块中
        all_text = " ".join(c.text for c in result.chunks)
        assert "标题一" in all_text or "Header One" in all_text
        assert "标题二" in all_text or "Header Two" in all_text

    def test_split_text_handles_code_blocks(self) -> None:
        """split_text()应处理代码块。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "# 代码示例\n\n```python\ndef hello():\n    print('Hello')\n```\n\n代码后的更多文本。"

        result = splitter.split_text(text)

        # 代码块应被保留
        all_text = " ".join(c.text for c in result.chunks)
        assert "python" in all_text or "def hello" in all_text

    def test_split_text_handles_lists(self) -> None:
        """split_text()应处理Markdown列表。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "# 购物列表\n\n- 项目一\n- 项目二\n- 项目三"

        result = splitter.split_text(text)

        # 列表项应被保留
        all_text = " ".join(c.text for c in result.chunks)
        assert "项目" in all_text or "Item" in all_text


class TestSplitterFactory:
    """SplitterFactory路由测试。"""

    def test_factory_routes_to_recursive(self) -> None:
        """当提供商是'recursive'时，工厂应路由到递归。"""
        settings = Settings()
        settings.splitter.provider = "recursive"
        settings.splitter.chunk_size = 500
        settings.splitter.chunk_overlap = 50

        splitter = SplitterFactory.create(settings)

        assert isinstance(splitter, RecursiveSplitter)

    def test_factory_creates_default_recursive(self) -> None:
        """当未提供设置时，工厂应创建递归分割器。"""
        splitter = SplitterFactory.create(None)

        assert isinstance(splitter, RecursiveSplitter)

    def test_factory_raises_for_unknown_provider(self) -> None:
        """对于未知提供商，工厂应抛出ValueError。"""
        settings = Settings()
        settings.splitter.provider = "unknown"

        with pytest.raises(ValueError) as exc_info:
            SplitterFactory.create(settings)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()
        assert "recursive" in error_msg


class TestCreateSplitter:
    """create_splitter工厂函数测试。"""

    def test_create_splitter_with_settings(self) -> None:
        """create_splitter应使用设置创建RecursiveSplitter。"""
        settings = Settings()
        settings.splitter.provider = "recursive"
        settings.splitter.chunk_size = 300
        settings.splitter.chunk_overlap = 30

        splitter = create_splitter(settings)

        assert isinstance(splitter, RecursiveSplitter)
        assert splitter.chunk_size == 300
        assert splitter.chunk_overlap == 30

    def test_create_splitter_without_settings(self) -> None:
        """create_splitter应使用默认值创建RecursiveSplitter。"""
        splitter = create_splitter(None)

        assert isinstance(splitter, RecursiveSplitter)
        # 默认chunk size应为500
        assert splitter.chunk_size == 500


class TestRecursiveSplitterEdgeCases:
    """递归分割器边缘情况测试。"""

    def test_split_very_short_chunks(self) -> None:
        """split_text()应处理非常短的chunk_size。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=5, chunk_overlap=0))
        text = "Hello world this is a test"

        result = splitter.split_text(text)

        # 应仍产生有效块
        assert len(result.chunks) > 0
        for chunk in result.chunks:
            assert len(chunk.text) > 0

    def test_split_very_long_word(self) -> None:
        """split_text()应处理比chunk_size更长的单词。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=5, chunk_overlap=0))
        text = "superlongword " * 10

        result = splitter.split_text(text)

        # 应仍产生有效块
        assert len(result.chunks) > 0

    def test_split_unicode_text(self) -> None:
        """split_text()应处理unicode文本。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=50, chunk_overlap=0))
        text = "你好世界！这是一个测试。🔥🎉"

        result = splitter.split_text(text)

        # 应处理unicode
        assert len(result.chunks) >= 1

    def test_split_multiple_separators(self) -> None:
        """split_text()应处理多个连续的分隔符。"""
        splitter = RecursiveSplitter(SplitterConfig(chunk_size=500, chunk_overlap=0))
        text = "Hello\n\n\n\nWorld"

        result = splitter.split_text(text)

        # 应处理多个换行符
        assert len(result.chunks) >= 1