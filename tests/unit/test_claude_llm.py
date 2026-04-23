"""Claude LLM冒烟测试（使用模拟HTTP）。

测试Claude LLM实现正确处理HTTP响应，
以及工厂路由与claude提供商的配合工作。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import httpx

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import LLMResponse
from src.libs.llm.claude_llm import ClaudeLLM, create_llm as create_claude_llm
from src.libs.llm.llm_factory import LLMFactory


class TestClaudeLLM:
    """Claude LLM实现测试。"""

    def test_chat_validates_messages_shape(self) -> None:
        """chat()应验证消息格式并抛出清晰的错误。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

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
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "content": [{"text": "来自Claude的问候！"}]
        }

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = llm.chat([{"role": "user", "content": "你好"}])

            assert isinstance(result, LLMResponse)
            assert result.content == "来自Claude的问候！"

    def test_chat_includes_provider_in_error(self) -> None:
        """HTTP错误应在错误消息中包含提供商名称。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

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

            # 错误应提及Claude
            error_msg = str(exc_info.value).lower()
            assert "claude" in error_msg or "api" in error_msg

    def test_chat_converts_model_role_to_assistant(self) -> None:
        """chat()应将'model'角色转换为'assistant'用于Claude API。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.json.return_value = {
            "content": [{"text": "响应"}]
        }

        captured_payload = {}

        def capture_post(url, json=None, **kwargs):
            captured_payload["json"] = json
            return mock_response

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = capture_post
            mock_get_client.return_value = mock_client

            # 使用'model'角色（应转换为'assistant'）
            llm.chat([{"role": "model", "content": "你好"}])

            # 验证payload有'assistant'而不是'model'
            json_payload = captured_payload.get("json", {})
            messages = json_payload.get("messages", [])
            assert len(messages) == 1
            assert messages[0]["role"] == "assistant"
            assert messages[0]["content"] == "你好"

    def test_connection_error_includes_claude_info(self) -> None:
        """连接错误应在错误消息中包含Claude。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = ConnectionError("Connection refused")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Claude" in error_msg or "Connection" in error_msg

    def test_timeout_error_includes_claude_info(self) -> None:
        """超时错误应在错误消息中包含Claude。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_get_client.return_value = mock_client

            with pytest.raises(RuntimeError) as exc_info:
                llm.chat([{"role": "user", "content": "你好"}])

            error_msg = str(exc_info.value)
            assert "Claude" in error_msg or "timeout" in error_msg.lower()


class TestClaudeLLMFactory:
    """测试Claude提供商的工厂路由。"""

    def test_factory_routes_to_claude(self) -> None:
        """当提供商是'claude'时，工厂应路由到Claude。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test")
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
        assert "claude" in error_msg


class TestCreateClaudeLLM:
    """测试Claude的create_llm工厂函数。"""

    def test_create_claude_llm(self) -> None:
        """create_llm应创建ClaudeLLM实例。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test")
        llm = create_claude_llm(config)
        assert isinstance(llm, ClaudeLLM)

    def test_claude_llm_has_default_model(self) -> None:
        """如果未指定，ClaudeLLM应使用默认模型。"""
        config = LLMConfig(provider="claude", api_key="test")
        llm = ClaudeLLM(config)

        # 应设置默认模型
        assert llm.config.model == "claude-3-haiku-20240307" or llm.config.model is not None


class TestClaudeErrorMessages:
    """测试错误消息是否可读并包含提供商信息。"""

    def test_invalid_response_error(self) -> None:
        """无效的API响应应抛出提及Claude的错误。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test")
        llm = ClaudeLLM(config)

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
            assert "claude" in error_msg or "response" in error_msg

    def test_api_error_401(self) -> None:
        """401未授权应有清晰的错误消息。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="invalid-key")
        llm = ClaudeLLM(config)

        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized: Invalid API Key"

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
            # 不应泄露API key
            assert "invalid-key" not in error_msg
            assert "401" in error_msg

    def test_api_error_429_rate_limit(self) -> None:
        """429速率限制错误应正确包装。"""
        config = LLMConfig(provider="claude", model="claude-3-haiku", api_key="test-key")
        llm = ClaudeLLM(config)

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

            error_msg = str(exc_info.value)
            assert "Claude" in error_msg or "429" in error_msg