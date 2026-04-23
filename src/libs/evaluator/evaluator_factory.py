"""Evaluator 工厂类，用于根据配置创建 Evaluator 实例。"""

from src.core.settings import EvaluationConfig
from src.libs.evaluator.base_evaluator import BaseEvaluator, CustomEvaluator


class EvaluatorFactory:
    """根据配置创建 Evaluator 实例的工厂类。

    支持的提供者：
        - custom: 自定义轻量级评估器 (hit_rate, mrr)（默认）
        - ragas: RAGAS 评估框架
    """

    _PROVIDERS = {
        "custom": None,  # CustomEvaluator 是内置的
        "ragas": "src.libs.evaluator.ragas_evaluator",
    }

    @classmethod
    def create(cls, config: EvaluationConfig | None = None) -> BaseEvaluator:
        """根据配置创建 Evaluator 实例。

        Args:
            config: 可选的包含提供者设置的 EvaluationConfig。
                如果为 None 或提供者是 "custom"，返回 CustomEvaluator。

        Returns:
            针对配置提供者的 BaseEvaluator 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        if config is None:
            provider = "custom"
        else:
            provider = config.provider.lower()

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的 Evaluator 提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        if provider == "custom":
            return CustomEvaluator()

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_evaluator(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} Evaluator 实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的 Evaluator 提供者。

        Args:
            provider: 提供者名称（例如 'ragas'）。
            module_path: 完整模块路径（例如 'mypackage.evaluator.ragas'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path