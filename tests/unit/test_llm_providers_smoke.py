"""LLM提供商冒烟测试（使用模拟HTTP）。

测试LLM实现正确处理HTTP响应，
以及工厂路由与不同提供商的配合工作。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import LLMResponse
from src.libs.llm.openai_llm import OpenAILLM, create_llm as create_openai_llm
from src.libs.llm.azure_llm import AzureLLM, create_llm as create_azure_llm
from src.libs.llm.deepseek_llm import DeepSeekLLM, create_llm as create_deepseek_llm
from src.libs.llm.llm_factory import LLMFactory


class TestOpenAILLM:
    """OpenAI LLM实现测试。"""

    def test_chat_validates_messages_shape(self) -> None:
        """chat()应验证消息格式并抛出清晰的错误。"""
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test-key")
        llm = OpenAILLM(config)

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
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test-key")
        llm = OpenAILLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "来自OpenAI的问候！"}}]
        }

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = llm.chat([{"role": "user", "content": "你好"}])

            assert isinstance(result, LLMResponse)
            assert result.content == "来自OpenAI的问候！"

    def test_chat_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含提供商名称。"""
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test-key")
        llm = OpenAILLM(config)

        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized API key"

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

            # 错误应提及OpenAI
            error_msg = str(exc_info.value).lower()
            assert "openai" in error_msg or "api" in error_msg


class TestAzureLLM:
    """Azure LLM实现测试。"""

    def test_chat_validates_messages_shape(self) -> None:
        """chat()应验证消息格式。"""
        config = LLMConfig(
            provider="azure",
            model="gpt-4",
            api_key="test-key",
            base_url="https://test.openai.azure.com",
        )
        llm = AzureLLM(config)

        with pytest.raises(ValueError, match="不能为空"):
            llm.chat([])

        with pytest.raises(ValueError, match="缺少必需的 'role'"):
            llm.chat([{"content": "你好"}])

    def test_azure_requires_api_key_and_base_url(self) -> None:
        """Azure LLM应要求api_key和base_url。"""
        config = LLMConfig(provider="azure", model="gpt-4", api_key=None)
        llm = AzureLLM(config)

        with pytest.raises(ValueError, match="需要 Azure API key"):
            llm._get_client()

    def test_chat_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含Azure。"""
        config = LLMConfig(
            provider="azure",
            model="gpt-4",
            api_key="test-key",
            base_url="https://test.openai.azure.com",
        )
        llm = AzureLLM(config)

        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.text = "Not found"

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Not found",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value).lower()
            assert "azure" in error_msg


class TestDeepSeekLLM:
    """DeepSeek LLM实现测试。"""

    def test_chat_validates_messages_shape(self) -> None:
        """chat()应验证消息格式。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test-key")
        llm = DeepSeekLLM(config)

        with pytest.raises(ValueError, match="不能为空"):
            llm.chat([])

        with pytest.raises(ValueError, match="缺少必需的 'role'"):
            llm.chat([{"content": "你好"}])

    def test_chat_with_mocked_response(self) -> None:
        """当HTTP成功时chat()应返回LLMResponse。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test-key")
        llm = DeepSeekLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "来自DeepSeek的问候！"}}]
        }

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = llm.chat([{"role": "user", "content": "你好"}])

            assert isinstance(result, LLMResponse)
            assert result.content == "来自DeepSeek的问候！"

    def test_chat_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含DeepSeek。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test-key")
        llm = DeepSeekLLM(config)

        mock_response = Mock()
        mock_response.status_code = 429
        mock_response.text = "Rate limit exceeded"

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_post = Mock(side_effect=httpx.HTTPStatusError(
                "Rate limit",
                request=Mock(),
                response=mock_response,
            ))
            mock_client.post = mock_post
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value).lower()
            assert "deepseek" in error_msg or "api" in error_msg


class TestLLMFactoryRouting:
    """测试不同提供商的工厂路由。"""

    def test_factory_routes_to_openai(self) -> None:
        """当提供商是'openai'时，工厂应路由到OpenAI。"""
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test")
        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_llm.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = LLMFactory.create(config)

            mock_module.create_llm.assert_called_once_with(config)
            assert result is mock_module.create_llm.return_value

    def test_factory_routes_to_azure(self) -> None:
        """当提供商是'azure'时，工厂应路由到Azure。"""
        config = LLMConfig(
            provider="azure",
            model="gpt-4",
            api_key="test",
            base_url="https://test.openai.azure.com",
        )
        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_llm.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = LLMFactory.create(config)

            mock_module.create_llm.assert_called_once()
            call_args = mock_module.create_llm.call_args[0][0]
            assert call_args.provider == "azure"

    def test_factory_routes_to_deepseek(self) -> None:
        """当提供商是'deepseek'时，工厂应路由到DeepSeek。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test")
        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_llm.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = LLMFactory.create(config)

            mock_module.create_llm.assert_called_once()
            call_args = mock_module.create_llm.call_args[0][0]
            assert call_args.provider == "deepseek"

    def test_factory_raises_for_unknown_provider(self) -> None:
        """对于未知提供商，工厂应抛出带有清晰消息的ValueError。"""
        config = LLMConfig(provider="unknown", model="test", api_key="test")

        with pytest.raises(ValueError) as exc_info:
            LLMFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()
        assert "openai" in error_msg
        assert "claude" in error_msg
        assert "deepseek" in error_msg


class TestCreateLLMFunctions:
    """测试每个提供商的create_llm工厂函数。"""

    def test_create_openai_llm(self) -> None:
        """create_llm应创建OpenAILLM实例。"""
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test")
        llm = create_openai_llm(config)
        assert isinstance(llm, OpenAILLM)

    def test_create_azure_llm(self) -> None:
        """create_llm应创建AzureLLM实例。"""
        config = LLMConfig(
            provider="azure",
            model="gpt-4",
            api_key="test",
            base_url="https://test.openai.azure.com",
        )
        llm = create_azure_llm(config)
        assert isinstance(llm, AzureLLM)

    def test_create_deepseek_llm(self) -> None:
        """create_llm应创建DeepSeekLLM实例。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test")
        llm = create_deepseek_llm(config)
        assert isinstance(llm, DeepSeekLLM)


class TestProviderErrorMessages:
    """测试错误消息是否可读并包含提供商信息。"""

    def test_openai_invalid_response_error(self) -> None:
        """无效的API响应应抛出提及OpenAI的错误。"""
        config = LLMConfig(provider="openai", model="gpt-4", api_key="test")
        llm = OpenAILLM(config)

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
            assert "openai" in error_msg or "response" in error_msg

    def test_deepseek_connection_error(self) -> None:
        """连接错误应包装提供商信息。"""
        config = LLMConfig(provider="deepseek", model="deepseek-chat", api_key="test")
        llm = DeepSeekLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = ConnectionError("Connection refused")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "DeepSeek" in error_msg or "Connection" in error_msg

    def test_azure_timeout_error(self) -> None:
        """超时错误应包装提供商信息。"""
        config = LLMConfig(
            provider="azure",
            model="gpt-4",
            api_key="test",
            base_url="https://test.openai.azure.com",
        )
        llm = AzureLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Azure" in error_msg or "timeout" in error_msg.lower()