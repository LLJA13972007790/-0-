"""LLM工厂测试。"""

import pytest
from unittest.mock import patch

from src.core.settings import LLMConfig, Settings
from src.libs.llm.base_llm import BaseLLM, LLMResponse
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.openai_llm import OpenAILLM


class FakeLLM(BaseLLM):
    """用于测试的假LLM实现。"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.call_count = 0

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.call_count += 1
        self._validate_messages(messages)
        return LLMResponse(content=f"假响应: {messages[-1]['content']}")


class TestLLMFactoryCreate:
    """测试 LLMFactory.create() 路由逻辑。"""

    def test_unknown_provider_raises_valueerror(self) -> None:
        """未知提供商应抛出带有清晰消息的 ValueError。"""
        config = LLMConfig(provider="unknown_provider", model="test")
        with pytest.raises(ValueError, match="不支持的 LLM 提供商"):
            LLMFactory.create(config)

    def test_unsupported_provider_error_message_lists_providers(self) -> None:
        """错误消息应列出支持的提供商。"""
        config = LLMConfig(provider="bad_provider", model="test")
        with pytest.raises(ValueError) as exc_info:
            LLMFactory.create(config)
        error_msg = str(exc_info.value)
        assert "bad_provider" in error_msg
        assert "openai" in error_msg
        assert "claude" in error_msg

    def test_factory_routes_by_provider(self) -> None:
        """工厂应根据提供商路由到正确的实现。"""
        # 测试工厂在 _PROVIDERS 字典中查找提供商
        # 我们通过检查提供商路由逻辑来验证这一点
        original_providers = dict(LLMFactory._PROVIDERS)

        try:
            # 注册一个测试提供商
            def fake_create(config: LLMConfig) -> BaseLLM:
                return FakeLLM(config)

            LLMFactory._PROVIDERS = {"fake": "fake_module"}

            with patch("importlib.import_module", return_value=type("MockModule", (), {"create_llm": fake_create})):
                config = LLMConfig(provider="fake", model="test-model")
                llm = LLMFactory.create(config)
                assert isinstance(llm, FakeLLM)
        finally:
            LLMFactory._PROVIDERS = original_providers


class TestBaseLLMInterface:
    """测试 BaseLLM 抽象接口。"""

    def test_fake_llm_responds_to_chat(self) -> None:
        """假LLM应响应带有有效消息的聊天。"""
        config = LLMConfig(provider="fake", model="test")
        llm = FakeLLM(config)

        messages = [{"role": "user", "content": "你好！"}]
        response = llm.chat(messages)

        assert isinstance(response, LLMResponse)
        assert "你好！" in response.content
        assert llm.call_count == 1

    def test_base_llm_validates_empty_messages(self) -> None:
        """BaseLLM应拒绝空消息列表。"""
        config = LLMConfig(provider="fake", model="test")
        llm = FakeLLM(config)

        with pytest.raises(ValueError, match="不能为空"):
            llm.chat([])

    def test_base_llm_validates_message_format(self) -> None:
        """BaseLLM应验证消息格式。"""
        config = LLMConfig(provider="fake", model="test")
        llm = FakeLLM(config)

        # 缺少 role
        with pytest.raises(ValueError, match="缺少必需的 'role'"):
            llm.chat([{"content": "你好"}])

        # 缺少 content
        with pytest.raises(ValueError, match="缺少必需的 'content'"):
            llm.chat([{"role": "user"}])

        # 类型错误
        with pytest.raises(ValueError, match="必须是列表"):
            llm.chat("不是列表")


class TestLLMFactoryRegisterProvider:
    """测试提供商注册。"""

    def test_register_new_provider(self) -> None:
        """应该能够注册新的提供商。"""
        original_providers = dict(LLMFactory._PROVIDERS)

        try:
            LLMFactory.register_provider("custom", "mypackage.custom_llm")
            assert "custom" in LLMFactory._PROVIDERS
            assert LLMFactory._PROVIDERS["custom"] == "mypackage.custom_llm"
        finally:
            LLMFactory._PROVIDERS = original_providers

    def test_register_provider_case_insensitive(self) -> None:
        """提供商注册应该不区分大小写。"""
        original_providers = dict(LLMFactory._PROVIDERS)

        try:
            LLMFactory.register_provider("CUSTOM", "mypackage.custom_llm")
            assert "custom" in LLMFactory._PROVIDERS
        finally:
            LLMFactory._PROVIDERS = original_providers


class TestLLMFactoryIntegration:
    """使用实际设置加载的集成测试。"""

    def test_create_openai_llm_from_settings(self) -> None:
        """当 httpx 可用时，工厂应从设置创建 OpenAI LLM。"""
        settings = Settings()
        settings.llm.provider = "openai"
        settings.llm.model = "gpt-4o-mini"

        # 由于 httpx 已安装，应该能成功创建
        llm = LLMFactory.create(settings.llm)
        assert llm is not None
        assert isinstance(llm, OpenAILLM)