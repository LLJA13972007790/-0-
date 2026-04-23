"""Ollama LLM冒烟测试（使用模拟HTTP）。

测试Ollama LLM实现正确处理HTTP响应，
以及工厂路由与ollama提供商的配合工作。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import LLMResponse
from src.libs.llm.ollama_llm import OllamaLLM, create_llm as create_ollama_llm
from src.libs.llm.llm_factory import LLMFactory


class TestOllamaLLM:
    """Ollama LLM实现测试。"""

    def test_chat_validates_messages_shape(self) -> None:
        """chat()应验证消息格式并抛出清晰的错误。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        # 空消息应抛出带有清晰消息的ValueError
        with pytest.raises(ValueError, match="不能为空"):
            llm.chat([])

        # 缺少role应抛出清晰错误
        with pytest.raises(ValueError, match="缺少必需的 'role'"):
            llm.chat([{"content": "你好"}])

        # 缺少content应抛出清晰错误
        with pytest.raises(ValueError, match="缺少必需的 'content'"):
            llm.chat([{"role": "user"}])

        # 非列表应抛出清晰错误
        with pytest.raises(ValueError, match="必须是列表"):
            llm.chat("不是列表")

    def test_chat_with_mocked_response(self) -> None:
        """当HTTP成功时chat()应返回LLMResponse。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "message": {"content": "来自Ollama的问候！"}
        }

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = llm.chat([{"role": "user", "content": "你好"}])

            assert isinstance(result, LLMResponse)
            assert result.content == "来自Ollama的问候！"

    def test_chat_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含提供商名称。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Internal error",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            # 错误应提及Ollama
            error_msg = str(exc_info.value).lower()
            assert "ollama" in error_msg or "api" in error_msg

    def test_connection_error_includes_ollama_info(self) -> None:
        """连接错误应在错误消息中包含Ollama。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = ConnectionError("Connection refused")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Ollama" in error_msg or "Connection" in error_msg

    def test_timeout_error_includes_ollama_info(self) -> None:
        """超时错误应在错误消息中包含Ollama。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Ollama" in error_msg or "timeout" in error_msg.lower()

    def test_uses_default_base_url(self) -> None:
        """Ollama应使用localhost:11434作为默认基础URL。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        with patch.object(httpx, "Client") as mock_client_class:
            mock_client_class.return_value = MagicMock()
            llm._get_client()
            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args[1]
            assert call_kwargs["base_url"] == "http://localhost:11434"

    def test_uses_custom_base_url(self) -> None:
        """Ollama应在提供时使用自定义base_url。"""
        config = LLMConfig(
            provider="ollama",
            model="llama2",
            api_key=None,
            base_url="http://custom:8080",
        )
        llm = OllamaLLM(config)

        with patch.object(httpx, "Client") as mock_client_class:
            mock_client_class.return_value = MagicMock()
            llm._get_client()
            mock_client_class.assert_called_once()
            call_kwargs = mock_client_class.call_args[1]
            assert call_kwargs["base_url"] == "http://custom:8080"

    def test_payload_includes_model_and_messages(self) -> None:
        """chat()应向Ollama API发送正确的payload。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {"message": {"content": "你好"}}

        captured_payload = {}

        def capture_post(url, json=None, **kwargs):
            captured_payload["json"] = json
            return mock_response

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = capture_post
            mock_get_client.return_value = mock_client

            llm.chat([{"role": "user", "content": "你好"}])

            json_payload = captured_payload.get("json", {})
            assert json_payload["model"] == "llama2"
            assert json_payload["messages"] == [{"role": "user", "content": "你好"}]
            assert json_payload["stream"] is False


class TestOllamaLLMFactory:
    """测试Ollama提供商的工厂路由。"""

    def test_factory_routes_to_ollama(self) -> None:
        """当提供商是'ollama'时，工厂应路由到Ollama。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_llm.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = LLMFactory.create(config)

            mock_module.create_llm.assert_called_once_with(config)
            assert result is mock_module.create_llm.return_value

    def test_factory_raises_for_unknown_provider(self) -> None:
        """工厂应抛出带有清晰消息的ValueError。"""
        config = LLMConfig(provider="unknown", model="test", api_key="test")

        with pytest.raises(ValueError) as exc_info:
            LLMFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()
        # 应列出支持的提供商
        assert "ollama" in error_msg


class TestCreateOllamaLLM:
    """测试Ollama的create_llm工厂函数。"""

    def test_create_ollama_llm(self) -> None:
        """create_llm应创建OllamaLLM实例。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = create_ollama_llm(config)
        assert isinstance(llm, OllamaLLM)

    def test_ollama_llm_uses_provided_model(self) -> None:
        """OllamaLLM应使用配置中指定的模型。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        assert llm.config.model == "llama2"

    def test_ollama_llm_chat_uses_default_model_in_payload(self) -> None:
        """chat()应在payload中使用config.model（默认为gpt-4o-mini来自配置）。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {"message": {"content": "你好"}}

        captured_payload = {}

        def capture_post(url, json=None, **kwargs):
            captured_payload["json"] = json
            return mock_response

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = capture_post
            mock_get_client.return_value = mock_client

            llm.chat([{"role": "user", "content": "你好"}])

            json_payload = captured_payload.get("json", {})
            # 应使用配置中的模型，而不是硬编码的默认值
            assert json_payload["model"] == "llama2"


class TestOllamaErrorMessages:
    """测试错误消息是否可读并包含提供商信息。"""

    def test_invalid_response_error(self) -> None:
        """无效的API响应应抛出提及Ollama的错误。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {"invalid": "response"}

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value).lower()
            assert "ollama" in error_msg or "response" in error_msg

    def test_api_error_500(self) -> None:
        """500内部错误应有清晰的错误消息。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Internal error",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Ollama" in error_msg or "500" in error_msg

    def test_no_api_key_leak_in_errors(self) -> None:
        """错误消息不应泄露敏感配置。"""
        config = LLMConfig(provider="ollama", model="llama2", api_key=None)
        llm = OllamaLLM(config)

        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Unauthorized",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            # Ollama不使用API key，所以None不应出现
            assert error_msg.count("None") == 0 or "None" not in error_msg.split("RuntimeError")[1]