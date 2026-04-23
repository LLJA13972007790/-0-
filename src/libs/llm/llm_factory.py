"""LLM 工厂类，用于根据配置创建 LLM 实例。"""

from src.core.settings import LLMConfig
from src.libs.llm.base_llm import BaseLLM


class LLMFactory:
    """根据提供者配置创建 LLM 实例的工厂类。

    支持的提供者：
        - openai: OpenAI GPT 模型
        - azure: Azure OpenAI
        - claude: Anthropic Claude
        - ollama: 本地 Ollama
        - deepseek: DeepSeek
    """

    _PROVIDERS = {
        "openai": "src.libs.llm.openai_llm",
        "azure": "src.libs.llm.azure_llm",
        "claude": "src.libs.llm.claude_llm",
        "ollama": "src.libs.llm.ollama_llm",
        "deepseek": "src.libs.llm.deepseek_llm",
    }

    @classmethod
    def create(cls, config: LLMConfig) -> BaseLLM:
        """根据配置创建 LLM 实例。

        Args:
            config: 包含 provider、model 和 API 设置的 LLMConfig。

        Returns:
            针对配置提供者的 BaseLLM 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        provider = config.provider.lower()

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的 LLM 提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        # 延迟导入以避免循环依赖和可选依赖
        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_llm(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} LLM 实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的 LLM 提供者。

        Args:
            provider: 提供者名称（例如 'openai'）。
            module_path: 完整模块路径（例如 'mypackage.llm.openai_llm'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path