"""Embedding提供商冒烟测试（使用模拟HTTP）。

测试Embedding实现正确处理HTTP响应，
以及工厂路由与不同提供商的配合工作。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import httpx

from src.core.settings import EmbeddingConfig
from src.libs.embedding.base_embedding import EmbeddingResult
from src.libs.embedding.openai_embedding import OpenAIEmbedding, create_embedding as create_openai_embedding
from src.libs.embedding.embedding_factory import EmbeddingFactory


class TestOpenAIEmbedding:
    """OpenAI Embedding实现测试。"""

    def test_embed_validates_input_format(self) -> None:
        """embed()应验证输入格式。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        # 非列表输入应抛出ValueError
        with pytest.raises(ValueError, match="必须是列表"):
            embedding.embed("不是列表")

        # 带非字符串的列表应抛出ValueError
        with pytest.raises(ValueError, match="必须是字符串"):
            embedding.embed(["有效", 123, "也有效"])

    def test_embed_with_mocked_response(self) -> None:
        """当HTTP成功时embed()应返回EmbeddingResult。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "data": [
                {"embedding": [0.1, 0.2, 0.3]},
                {"embedding": [0.4, 0.5, 0.6]},
            ],
            "model": "text-embedding-3-small",
        }

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = embedding.embed(["文本1", "文本2"])

            assert isinstance(result, EmbeddingResult)
            assert len(result.vectors) == 2
            assert result.vectors[0] == [0.1, 0.2, 0.3]
            assert result.model == "text-embedding-3-small"

    def test_embed_empty_input_returns_empty_vectors(self) -> None:
        """空列表的embed()应返回空向量。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        result = embedding.embed([])

        assert isinstance(result, EmbeddingResult)
        assert result.vectors == []

    def test_embed_single_text(self) -> None:
        """embed()应处理单个文本输入。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3]}],
            "model": "text-embedding-3-small",
        }

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = embedding.embed(["单个文本"])

            assert len(result.vectors) == 1
            assert result.vectors[0] == [0.1, 0.2, 0.3]

    def test_embed_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含提供商名称。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Unauthorized",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value).lower()
            assert "openai" in error_msg or "api" in error_msg

    def test_embed_connection_error(self) -> None:
        """连接错误应包装提供商信息。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = ConnectionError("Connection refused")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value)
            assert "OpenAI" in error_msg or "Connection" in error_msg

    def test_embed_timeout_error(self) -> None:
        """超时错误应包装提供商信息。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value)
            assert "OpenAI" in error_msg or "timeout" in error_msg.lower()


class TestEmbeddingFactory:
    """测试不同embedding提供商的工厂路由。"""

    def test_factory_routes_to_openai(self) -> None:
        """当提供商是'openai'时，工厂应路由到OpenAI。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_embedding.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = EmbeddingFactory.create(config)

            mock_module.create_embedding.assert_called_once_with(config)
            assert result is mock_module.create_embedding.return_value

    def test_factory_raises_for_unknown_provider(self) -> None:
        """对于未知提供商，工厂应抛出带有清晰消息的ValueError。"""
        config = EmbeddingConfig(provider="unknown", model="test", api_key="test")

        with pytest.raises(ValueError) as exc_info:
            EmbeddingFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()
        assert "openai" in error_msg
        assert "local" in error_msg


class TestCreateOpenAIEmbedding:
    """测试OpenAI的create_embedding工厂函数。"""

    def test_create_openai_embedding(self) -> None:
        """create_embedding应创建OpenAIEmbedding实例。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = create_openai_embedding(config)
        assert isinstance(embedding, OpenAIEmbedding)

    def test_openai_embedding_has_default_model(self) -> None:
        """OpenAIEmbedding应有默认模型常量。"""
        assert OpenAIEmbedding.DEFAULT_MODEL == "text-embedding-3-small"


class TestOpenAIEmbeddingResult:
    """测试EmbeddingResult结构。"""

    def test_embedding_result_has_vectors_and_model(self) -> None:
        """EmbeddingResult应包含向量、模型和维度。"""
        result = EmbeddingResult(
            vectors=[[0.1, 0.2], [0.3, 0.4]],
            model="text-embedding-3-small",
            dimension=2,
        )

        assert len(result.vectors) == 2
        assert result.dimension == 2
        assert result.model == "text-embedding-3-small"

    def test_embedding_result_dimension_is_none_for_empty(self) -> None:
        """空向量的EmbeddingResult维度应为None。"""
        result = EmbeddingResult(vectors=[], model="test")
        assert result.dimension is None


class TestOpenAIEmbeddingPayload:
    """测试向OpenAI API发送的正确payload。"""

    def test_embed_sends_batch_correctly(self) -> None:
        """embed()应在单个请求中发送批量文本。"""
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small", api_key="test")
        embedding = OpenAIEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "data": [
                {"embedding": [0.1, 0.2]},
                {"embedding": [0.3, 0.4]},
            ],
            "model": "text-embedding-3-small",
        }

        captured_payload = {}

        def capture_post(url, json=None, **kwargs):
            captured_payload["json"] = json
            return mock_response

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = capture_post
            mock_get_client.return_value = mock_client

            embedding.embed(["文本1", "文本2"])

            json_payload = captured_payload.get("json", {})
            assert json_payload["model"] == "text-embedding-3-small"
            assert json_payload["input"] == ["文本1", "文本2"]