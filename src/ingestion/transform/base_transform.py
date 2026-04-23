"""数据转换的抽象基类。

此模块定义了所有转换实现必须遵循的抽象基类，
以确保块精炼和富化操作的一致接口。
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Any, Dict
import logging

from src.ingestion.models import Chunk


logger = logging.getLogger(__name__)


class BaseTransform(ABC):
    """数据转换的抽象基类。

    转换对块进行操作，可以修改文本、元数据或两者。
    它们支持可选的 LLM 增强，并在 LLM 不可用时回退到基于规则的处理。

    Attributes:
        enabled: 此转换是否启用。
        use_llm: 当可用时是否使用 LLM 增强。
    """

    def __init__(self, enabled: bool = True, use_llm: bool = False):
        """初始化转换。

        Args:
            enabled: 此转换是否处于活动状态。
            use_llm: 是否尝试 LLM 增强。
        """
        self.enabled = enabled
        self.use_llm = use_llm

    @abstractmethod
    def transform(self, chunk: Chunk) -> Chunk:
        """转换单个块。

        Args:
            chunk: 要转换的块。

        Returns:
            转换后的块。

        Raises:
            ValueError: 如果块无效。
        """
        pass

    def transform_batch(self, chunks: List[Chunk]) -> List[Chunk]:
        """批量转换块。

        默认实现为每个块调用 transform()。
        子类可以覆盖以进行批量优化。

        Args:
            chunks: 要转换的块列表。

        Returns:
            转换后的块列表。
        """
        return [self.transform(chunk) for chunk in chunks]

    def _create_fallback_result(self, chunk: Chunk, reason: str, transform_name: str = "unknown") -> Chunk:
        """当 LLM 处理失败时创建回退结果。

        Args:
            chunk: 原始块。
            reason: 回退原因（例如 'llm_unavailable', 'llm_error'）。
            transform_name: 转换器名称，用于记录特定转换器的错误。

        Returns:
            带有回退元数据的块。
        """
        chunk.metadata["transform_fallback"] = reason
        chunk.metadata["transform_fallback_reason"] = reason
        chunk.metadata[f"transform_error_{transform_name}"] = reason
        return chunk

    def _log_transform(self, chunk_id: str, action: str) -> None:
        """记录转换操作。

        Args:
            chunk_id: 被转换的块的 ID。
            action: 操作描述。
        """
        logger.debug(f"Transform [{action}] chunk={chunk_id}")


class TransformConfig:
    """转换的配置。

    Attributes:
        enabled: 转换是否启用。
        use_llm: 是否使用 LLM 增强。
        llm_config: 可选的 LLM 配置字典。
    """

    def __init__(
        self,
        enabled: bool = True,
        use_llm: bool = False,
        llm_config: Optional[Dict[str, Any]] = None
    ):
        """初始化转换配置。

        Args:
            enabled: 转换是否处于活动状态。
            use_llm: 当可用时是否使用 LLM。
            llm_config: 可选的 LLM 配置。
        """
        self.enabled = enabled
        self.use_llm = use_llm
        self.llm_config = llm_config or {}