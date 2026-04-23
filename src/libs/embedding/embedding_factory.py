"""Embedding 工厂类，用于根据配置创建 Embedding 实例。"""

from src.core.settings import EmbeddingConfig
from src.libs.embedding.base_embedding import BaseEmbedding


class EmbeddingFactory:
    """根据提供者配置创建 Embedding 实例的工厂类。

    支持的提供者：
        - openai: OpenAI text-embedding-3 模型
        - local: 本地 embedding 模型 (BGE, Ollama)
    """

    _PROVIDERS = {
        "openai": "src.libs.embedding.openai_embedding",
        "local": "src.libs.embedding.local_embedding",
    }

    @classmethod
    def create(cls, config: EmbeddingConfig) -> BaseEmbedding:
        """根据配置创建 Embedding 实例。

        Args:
            config: 包含 provider、model 和 API 设置的 EmbeddingConfig。

        Returns:
            针对配置提供者的 BaseEmbedding 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        provider = config.provider.lower()

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的 Embedding 提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_embedding(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} Embedding 实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的 Embedding 提供者。

        Args:
            provider: 提供者名称（例如 'openai'）。
            module_path: 完整模块路径（例如 'mypackage.embedding.openai'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path