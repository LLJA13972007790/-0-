"""Reranker 工厂类，用于根据配置创建 Reranker 实例。"""

from src.core.settings import RerankConfig
from src.libs.reranker.base_reranker import BaseReranker, NoneReranker


class RerankerFactory:
    """根据配置创建 Reranker 实例的工厂类。

    支持的提供者：
        - none: 不做任何操作的重排序器，保持原始顺序（默认）
        - cross-encoder: 用于重排序的交叉编码器模型
        - llm: 基于 LLM 的重排序
    """

    _PROVIDERS = {
        "none": None,  # NoneReranker 是内置的
        "cross-encoder": "src.libs.reranker.cross_encoder_reranker",
        "llm": "src.libs.reranker.llm_reranker",
    }

    @classmethod
    def create(cls, config: RerankConfig | None = None) -> BaseReranker:
        """根据配置创建 Reranker 实例。

        Args:
            config: 可选的包含提供者设置的 RerankConfig。
                如果为 None 或提供者是 "none"，返回 NoneReranker。

        Returns:
            针对配置提供者的 BaseReranker 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        if config is None:
            provider = "none"
        else:
            provider = config.provider.lower()

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(k for k in cls._PROVIDERS if k != "none"))
            raise ValueError(
                f"不支持的 Reranker 提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        if provider == "none":
            return NoneReranker()

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_reranker(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} Reranker 实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的 Reranker 提供者。

        Args:
            provider: 提供者名称（例如 'cross-encoder'）。
            module_path: 完整模块路径（例如 'mypackage.reranker.cross_encoder'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path