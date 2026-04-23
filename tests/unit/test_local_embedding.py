"""本地Embedding实现冒烟测试（使用模拟HTTP）。

测试本地（BGE/Ollama）Embedding实现正确处理HTTP响应，
以及工厂路由与local提供商的配合工作。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import httpx

from src.core.settings import EmbeddingConfig
from src.libs.embedding.base_embedding import EmbeddingResult
from src.libs.embedding.local_embedding import LocalEmbedding, create_embedding as create_local_embedding
from src.libs.embedding.embedding_factory import EmbeddingFactory


class TestLocalEmbedding:
    """本地Embedding实现测试。"""

    def test_embed_validates_input_format(self) -> None:
        """embed()应验证输入格式。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        # 非列表输入应抛出ValueError
        with pytest.raises(ValueError, match="必须是列表"):
            embedding.embed("不是列表")

        # 带非字符串的列表应抛出ValueError
        with pytest.raises(ValueError, match="必须是字符串"):
            embedding.embed(["有效", 123, "也有效"])

    def test_embed_empty_input_returns_empty_vectors(self) -> None:
        """空列表的embed()应返回空向量。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        result = embedding.embed([])

        assert isinstance(result, EmbeddingResult)
        assert result.vectors == []

    def test_embed_with_mocked_single_response(self) -> None:
        """embed()应为单个文本返回EmbeddingResult。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "embedding": [0.1, 0.2, 0.3, 0.4, 0.5],
        }

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = embedding.embed(["单个文本"])

            assert isinstance(result, EmbeddingResult)
            assert len(result.vectors) == 1
            assert result.vectors[0] == [0.1, 0.2, 0.3, 0.4, 0.5]
            assert result.model == "bge-en"

    def test_embed_with_mocked_batch_responses(self) -> None:
        """embed()应通过每个文本调用一次API来处理多个文本。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        # 为每个文本创建模拟响应
        responses = [
            Mock(status_code=200, text="", json=lambda: {"embedding": [0.1, 0.2, 0.3]}),
            Mock(status_code=200, text="", json=lambda: {"embedding": [0.4, 0.5, 0.6]}),
        ]
        response_iter = iter(responses)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = lambda url, json=None, **kwargs: next(response_iter)
            mock_get_client.return_value = mock_client

            result = embedding.embed(["文本1", "文本2"])

            assert isinstance(result, EmbeddingResult)
            assert len(result.vectors) == 2
            assert result.vectors[0] == [0.1, 0.2, 0.3]
            assert result.vectors[1] == [0.4, 0.5, 0.6]

    def test_embed_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含提供商名称。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Internal error",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value).lower()
            assert "local" in error_msg or "embedding" in error_msg

    def test_embed_connection_error(self) -> None:
        """连接错误应包装提供商信息。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = ConnectionError("Connection refused")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value)
            assert "Local" in error_msg or "Connection" in error_msg

    def test_embed_timeout_error(self) -> None:
        """超时错误应包装提供商信息。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                embedding.embed(["测试"])

            error_msg = str(exc_info.value)
            assert "Local" in error_msg or "timeout" in error_msg.lower()

    def test_uses_default_base_url(self) -> None:
        """本地Embedding应使用localhost:11434作为默认基础URL。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        with patch.object(httpx, "Client") as mock_client_class:
            mock_client_class.return_value = MagicMock()
            embedding._get_client()
            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args[1]
            assert call_kwargs["base_url"] == "http://localhost:11434"

    def test_uses_custom_base_url(self) -> None:
        """本地Embedding应在提供时使用自定义base_url。"""
        config = EmbeddingConfig(
            provider="local",
            model="bge-en",
            api_key=None,
            base_url="http://custom:8080",
        )
        embedding = LocalEmbedding(config)

        with patch.object(httpx, "Client") as mock_client_class:
            mock_client_class.return_value = MagicMock()
            embedding._get_client()
            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args[1]
            assert call_kwargs["base_url"] == "http://custom:8080"


class TestLocalEmbeddingFactory:
    """测试本地提供商的工厂路由。"""

    def test_factory_routes_to_local(self) -> None:
        """当提供商是'local'时，工厂应路由到本地。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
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


class TestCreateLocalEmbedding:
    """测试本地的create_embedding工厂函数。"""

    def test_create_local_embedding(self) -> None:
        """create_embedding应创建LocalEmbedding实例。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = create_local_embedding(config)
        assert isinstance(embedding, LocalEmbedding)


class TestLocalEmbeddingDimension:
    """测试输出维度是否稳定。"""

    def test_embed_returns_consistent_dimension(self) -> None:
        """embed()应返回具有一致维度的向量。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "embedding": [0.1, 0.2, 0.3, 0.4, 0.5],  # 5维
        }

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = embedding.embed(["测试"])

            assert result.dimension == 5
            assert len(result.vectors[0]) == 5

    def test_embed_batch_returns_same_dimension(self) -> None:
        """批量embedding应返回所有向量相同维度。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        responses = [
            Mock(status_code=200, text="", json=lambda: {"embedding": [0.1, 0.2, 0.3]}),
            Mock(status_code=200, text="", json=lambda: {"embedding": [0.4, 0.5, 0.6]}),
        ]
        response_iter = iter(responses)

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = lambda url, json=None, **kwargs: next(response_iter)
            mock_get_client.return_value = mock_client

            result = embedding.embed(["文本1", "文本2"])

            # 所有向量应具有相同维度
            assert result.dimension == 3
            for vec in result.vectors:
                assert len(vec) == 3


class TestLocalEmbeddingPayload:
    """测试向本地API发送的正确payload。"""

    def test_embed_sends_correct_payload_for_single(self) -> None:
        """embed()应为单个文本发送正确的payload。"""
        config = EmbeddingConfig(provider="local", model="bge-en", api_key=None)
        embedding = LocalEmbedding(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}

        captured_payload = {}

        def capture_post(url, json=None, **kwargs):
            captured_payload["json"] = json
            return mock_response

        with patch.object(embedding, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = capture_post
            mock_get_client.return_value = mock_client

            embedding.embed(["单个文本"])

            json_payload = captured_payload.get("json", {})
            assert json_payload["model"] == "bge-en"
            # 对于单个文本，input是一个字符串
            assert json_payload["input"] == "单个文本"