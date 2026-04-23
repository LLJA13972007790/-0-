"""分割器工厂类，用于根据配置创建 Splitter 实例。"""

from src.core.settings import Settings
from src.libs.splitter.base_splitter import BaseSplitter


class SplitterFactory:
    """根据配置创建 Splitter 实例的工厂类。

    支持的提供者：
        - recursive: 递归字符/文本分割（默认）
        - semantic: 语义感知分割
        - fixed: 固定大小分割
    """

    _PROVIDERS = {
        "recursive": "src.libs.splitter.recursive_splitter",
        "semantic": "src.libs.splitter.semantic_splitter",
        "fixed": "src.libs.splitter.fixed_splitter",
    }

    @classmethod
    def create(cls, settings: Settings | None = None) -> BaseSplitter:
        """根据配置创建 Splitter 实例。

        Args:
            settings: 可选的包含分割器配置的 Settings。
                如果为 None，使用默认的递归分割器。

        Returns:
            针对配置提供者的 BaseSplitter 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        if settings is None:
            # 默认使用递归分割器
            provider = "recursive"
        else:
            provider = settings.splitter.provider.lower() if hasattr(settings, 'splitter') else "recursive"

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的分割器提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_splitter(settings)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} 分割器实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的分割器提供者。

        Args:
            provider: 提供者名称（例如 'recursive'）。
            module_path: 完整模块路径（例如 'mypackage.splitter.recursive'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path

    @classmethod
    def create_with_config(cls, config: "SplitterConfig") -> BaseSplitter:
        """从 SplitterConfig 创建 Splitter 实例。

        Args:
            config: 包含提供者和参数的 SplitterConfig。

        Returns:
            针对配置提供者的 BaseSplitter 实例。
        """
        provider = config.provider.lower() if config.provider else "recursive"

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的分割器提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_splitter_with_config(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} 分割器实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e