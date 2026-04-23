"""VectorStore 工厂类，用于根据配置创建 VectorStore 实例。"""

from src.core.settings import VectorStoreConfig
from src.libs.vector_store.base_vector_store import BaseVectorStore


class VectorStoreFactory:
    """根据提供者配置创建 VectorStore 实例的工厂类。

    支持的提供者：
        - chroma: ChromaDB 向量存储（默认）
        - qdrant: Qdrant 向量存储
        - milvus: Milvus 向量存储
    """

    _PROVIDERS = {
        "chroma": "src.libs.vector_store.chroma_store",
        "qdrant": "src.libs.vector_store.qdrant_store",
        "milvus": "src.libs.vector_store.milvus_store",
    }

    @classmethod
    def create(cls, config: VectorStoreConfig) -> BaseVectorStore:
        """根据配置创建 VectorStore 实例。

        Args:
            config: 包含提供者和连接设置的 VectorStoreConfig。

        Returns:
            针对配置提供者的 BaseVectorStore 实例。

        Raises:
            ValueError: 如果提供者不支持。
            ImportError: 如果无法加载提供者实现。
        """
        provider = config.provider.lower()

        if provider not in cls._PROVIDERS:
            supported = ", ".join(sorted(cls._PROVIDERS.keys()))
            raise ValueError(
                f"不支持的 VectorStore 提供者: '{provider}'。"
                f"支持的提供者: {supported}"
            )

        module_path = cls._PROVIDERS[provider]
        try:
            from importlib import import_module

            module = import_module(module_path)
            return module.create_vector_store(config)
        except ImportError as e:
            raise ImportError(
                f"导入 {provider} VectorStore 实现失败: {e}。"
                f"请确保已安装相关包。"
            ) from e

    @classmethod
    def register_provider(cls, provider: str, module_path: str) -> None:
        """注册新的 VectorStore 提供者。

        Args:
            provider: 提供者名称（例如 'chroma'）。
            module_path: 完整模块路径（例如 'mypackage.vector_store.chroma'）。
        """
        cls._PROVIDERS[provider.lower()] = module_path