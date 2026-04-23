"""Embedding工厂测试。"""

import pytest
from unittest.mock import patch

from src.core.settings import EmbeddingConfig, Settings
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingResult
from src.libs.embedding.embedding_factory import EmbeddingFactory


class FakeEmbedding(BaseEmbedding):
    """用于测试的假Embedding实现。"""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.call_count = 0
        self.dimension = 4

    def embed(self, texts: list[str], trace=None) -> EmbeddingResult:
        self.call_count += 1
        self._validate_inputs(texts)
        # 返回稳定的假向量
        vectors = [[0.1] * self.dimension for _ in texts]
        return EmbeddingResult(
            vectors=vectors,
            model=self.config.model,
            dimension=self.dimension,
        )


class TestEmbeddingFactoryCreate:
    """测试 EmbeddingFactory.create() 路由逻辑。"""

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        config = EmbeddingConfig(provider="unknown_provider", model="test")
        with pytest.raises(ValueError, match="不支持的 Embedding 提供商"):
            EmbeddingFactory.create(config)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        config = EmbeddingConfig(provider="bad_provider", model="test")
        with pytest.raises(ValueError) as exc_info:
            EmbeddingFactory.create(config)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "openai" in error_msg

    def test_factory_routes_by_provider(self) -> None:
        """工厂应根据提供商路由到正确的实现。"""
        original_providers = dict(EmbeddingFactory._PROVIDERS)

        try:
            def fake_create(config: EmbeddingConfig) -> BaseEmbedding:
                return FakeEmbedding(config)

            EmbeddingFactory._PROVIDERS = {"fake": "fake_module"}

            with patch(
                "importlib.import_module",
                return_value=type("MockModule", (), {"create_embedding": fake_create}),
            ):
                config = EmbeddingConfig(provider="fake", model="test-model")
                embedding = EmbeddingFactory.create(config)
                assert isinstance(embedding, FakeEmbedding)
        finally:
            EmbeddingFactory._PROVIDERS = original_providers


class TestBaseEmbeddingInterface:
    """测试 BaseEmbedding 抽象接口。"""

    def test_fake_embedding_responds_to_embed(self) -> None:
        """假Embedding应响应带有有效输入的embed。"""
        config = EmbeddingConfig(provider="fake", model="test")
        embedding = FakeEmbedding(config)

        texts = ["你好世界", "测试文本"]
        result = embedding.embed(texts)

        assert isinstance(result, EmbeddingResult)
        assert len(result.vectors) == 2
        assert result.dimension == 4
        assert embedding.call_count == 1

    def test_base_embedding_validates_inputs(self) -> None:
        """BaseEmbedding应验证输入格式。"""
        config = EmbeddingConfig(provider="fake", model="test")
        embedding = FakeEmbedding(config)

        # 不是列表
        with pytest.raises(ValueError, match="必须是列表"):
            embedding.embed("不是列表")

        # 列表中类型错误
        with pytest.raises(ValueError, match="必须是字符串"):
            embedding.embed(["有效", 123])

    def test_base_embedding_empty_list(self) -> None:
        """BaseEmbedding应处理空列表。"""
        config = EmbeddingConfig(provider="fake", model="test")
        embedding = FakeEmbedding(config)

        result = embedding.embed([])
        assert isinstance(result, EmbeddingResult)
        assert result.vectors == []

    def test_embedding_dimension_calculation(self) -> None:
        """维度应该从向量正确计算。"""
        config = EmbeddingConfig(provider="fake", model="test")
        embedding = FakeEmbedding(config)
        embedding.dimension = 128

        texts = ["测试"]
        result = embedding.embed(texts)

        assert result.dimension == 128
        assert len(result.vectors[0]) == 128


class TestEmbeddingFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(EmbeddingFactory._PROVIDERS)

        try:
            EmbeddingFactory.register_provider("custom", "mypackage.custom_embedding")
            assert "custom" in EmbeddingFactory._PROVIDERS
            assert EmbeddingFactory._PROVIDERS["custom"] == "mypackage.custom_embedding"
        finally:
            EmbeddingFactory._PROVIDERS = original_providers


class TestEmbeddingFactoryIntegration:
    """使用实际设置加载的集成测试。"""

    def test_create_openai_embedding_from_settings(self) -> None:
        """当 httpx 可用时，工厂应从设置创建 OpenAI Embedding。"""
        from src.libs.embedding.openai_embedding import OpenAIEmbedding

        settings = Settings()
        settings.embedding.provider = "openai"
        settings.embedding.model = "text-embedding-3-small"

        # 由于 httpx 已安装，应该能成功创建
        embedding = EmbeddingFactory.create(settings.embedding)
        assert embedding is not None
        assert isinstance(embedding, OpenAIEmbedding)


class TestEmbeddingResult:
    """测试 EmbeddingResult 数据类。"""

    def test_embedding_result_creation(self) -> None:
        """EmbeddingResult应存储向量和元数据。"""
        result = EmbeddingResult(
            vectors=[[0.1, 0.2], [0.3, 0.4]],
            model="test-model",
            dimension=2,
        )
        assert len(result.vectors) == 2
        assert result.model == "test-model"
        assert result.dimension == 2

    def test_embedding_result_defaults(self) -> None:
        """EmbeddingResult维度应默认为None。"""
        result = EmbeddingResult(
            vectors=[[0.1, 0.2]],
            model="test-model",
        )
        assert result.dimension is None