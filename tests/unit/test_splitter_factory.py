"""分割器工厂测试。"""

import pytest
from unittest.mock import patch

from src.libs.splitter.base_splitter import BaseSplitter, SplitResult
from src.libs.splitter.splitter_factory import SplitterFactory
from src.ingestion.models import Chunk, Document


class FakeSplitter(BaseSplitter):
    """用于测试的假分割器实现。"""

    def __init__(self, provider: str = "fake"):
        self.provider = provider
        self.call_count = 0

    def split_document(self, document: Document, trace=None) -> SplitResult:
        self.call_count += 1
        self._validate_input(document.text)
        # 简单按句子分割用于测试
        texts = document.text.split(".")
        chunks = []
        offset = 0
        for text in texts:
            text = text.strip()
            if not text:
                continue
            chunk = Chunk(
                id=f"chunk_{hash(text) % 1000000}",
                text=text,
                metadata={"provider": self.provider},
                start_offset=offset,
                end_offset=offset + len(text),
            )
            chunks.append(chunk)
            offset += len(text) + 1  # +1 for the period
        return SplitResult(
            chunks=chunks,
            metadata={"provider": self.provider, "original_length": len(document.text)},
        )


class TestSplitterFactoryCreate:
    """测试 SplitterFactory.create() 路由逻辑。"""

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        from src.core.settings import Settings

        settings = Settings()
        settings.splitter.provider = "unknown_provider"

        with pytest.raises(ValueError, match="不支持的分割器提供商"):
            SplitterFactory.create(settings)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        from src.core.settings import Settings

        settings = Settings()
        settings.splitter.provider = "bad_provider"

        with pytest.raises(ValueError) as exc_info:
            SplitterFactory.create(settings)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "recursive" in error_msg

    def test_factory_routes_by_provider(self) -> None:
        """工厂应根据提供商路由到正确的实现。"""
        original_providers = dict(SplitterFactory._PROVIDERS)

        try:
            def fake_create(settings=None) -> BaseSplitter:
                return FakeSplitter(provider="fake")

            SplitterFactory._PROVIDERS = {"fake": "fake_module"}

            with patch(
                "importlib.import_module",
                return_value=type("MockModule", (), {"create_splitter": fake_create}),
            ):
                from src.core.settings import Settings

                settings = Settings()
                settings.splitter.provider = "fake"
                splitter = SplitterFactory.create(settings)
                assert isinstance(splitter, FakeSplitter)
        finally:
            SplitterFactory._PROVIDERS = original_providers

    def test_default_provider_is_recursive(self) -> None:
        """当设置为None时，工厂应默认为递归分割器。"""
        # 当设置为None时，应默认为recursive
        # 这会抛出ImportError因为模块不存在，但这是预期的
        # 我们只想验证它尝试加载'recursive'
        original_providers = dict(SplitterFactory._PROVIDERS)
        try:
            SplitterFactory._PROVIDERS = {"recursive": "nonexistent_module"}
            with pytest.raises(ImportError):
                SplitterFactory.create(None)
        finally:
            SplitterFactory._PROVIDERS = original_providers


class TestBaseSplitterInterface:
    """测试 BaseSplitter 抽象接口。"""

    def test_fake_splitter_responds_to_split(self) -> None:
        """假分割器应响应split_document。"""
        splitter = FakeSplitter()

        doc = Document(id="test", text="你好世界。这是一个是测试。分割工作。", metadata={})
        result = splitter.split_document(doc)

        assert isinstance(result, SplitResult)
        assert len(result.chunks) == 3
        assert result.metadata["original_length"] > 0
        assert splitter.call_count == 1

    def test_base_splitter_validates_input(self) -> None:
        """BaseSplitter应通过split_text验证输入格式。"""
        splitter = FakeSplitter()

        # 通过split_text，不是字符串
        with pytest.raises(ValueError, match="必须是字符串"):
            splitter.split_text(123)

        # 通过split_text，空字符串
        with pytest.raises(ValueError, match="不能为空"):
            splitter.split_text("")

    def test_splitter_handles_multiline_text(self) -> None:
        """分割器应处理多行文本。"""
        splitter = FakeSplitter()

        doc = Document(id="test", text="第一句。第二句。第三句。", metadata={})
        result = splitter.split_document(doc)

        assert len(result.chunks) == 3
        assert "第一句" in result.chunks[0].text or "First sentence" in result.chunks[0].text


class TestSplitterFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(SplitterFactory._PROVIDERS)

        try:
            SplitterFactory.register_provider("custom", "mypackage.custom_splitter")
            assert "custom" in SplitterFactory._PROVIDERS
            assert SplitterFactory._PROVIDERS["custom"] == "mypackage.custom_splitter"
        finally:
            SplitterFactory._PROVIDERS = original_providers


class TestSplitResult:
    """测试 SplitResult 数据类。"""

    def test_split_result_creation(self) -> None:
        """SplitResult应存储块和元数据。"""
        chunk1 = Chunk(id="c1", text="chunk1", metadata={}, start_offset=0, end_offset=6)
        chunk2 = Chunk(id="c2", text="chunk2", metadata={}, start_offset=7, end_offset=13)
        chunk3 = Chunk(id="c3", text="chunk3", metadata={}, start_offset=14, end_offset=20)
        result = SplitResult(
            chunks=[chunk1, chunk2, chunk3],
            metadata={"source": "test"},
        )
        assert len(result.chunks) == 3
        assert result.metadata["source"] == "test"

    def test_split_result_defaults(self) -> None:
        """SplitResult元数据应默认为None。"""
        chunk1 = Chunk(id="c1", text="chunk1", metadata={}, start_offset=0, end_offset=6)
        result = SplitResult(chunks=[chunk1])
        assert result.metadata is None

    def test_split_result_empty_chunks(self) -> None:
        """SplitResult应处理空块列表。"""
        result = SplitResult(chunks=[])
        assert result.chunks == []


class TestSplitterIntegration:
    """分割器功能集成测试。"""

    def test_splitter_preserves_order(self) -> None:
        """分割器应保留块的顺序。"""
        splitter = FakeSplitter()

        doc = Document(id="test", text="A. B. C. D.", metadata={})
        result = splitter.split_document(doc)

        assert result.chunks[0].text == "A"
        assert result.chunks[1].text == "B"
        assert result.chunks[2].text == "C"
        assert result.chunks[3].text == "D"

    def test_splitter_strips_whitespace(self) -> None:
        """分割器应去除块的空白。"""
        splitter = FakeSplitter()

        doc = Document(id="test", text="  你好  。  世界  。", metadata={})
        result = splitter.split_document(doc)

        for chunk in result.chunks:
            assert chunk.text == chunk.text.strip()