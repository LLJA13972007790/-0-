"""用于清理和增强块的块精炼转换。

此模块实现基于规则的降噪和可选的基于 LLM 的块精炼，
并提供适当的回退处理。

提示模板从 config/prompts/chunk_refinement.txt 文件加载。
"""

import re
import os
from typing import Optional, List, Dict, Any, Callable
import logging

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import BaseTransform, TransformConfig


logger = logging.getLogger(__name__)


# 获取项目根目录
def _get_project_root() -> str:
    """获取项目根目录。"""
    # 从 src/ingestion/transform/chunk_refiner.py 向上查找
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/ingestion/transform -> src -> 项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
    return project_root


def _load_prompt_from_file(file_path: str) -> str:
    """从文件加载提示模板。

    Args:
        file_path: 提示文件路径（可以是绝对路径或相对于项目根目录的路径）

    Returns:
        文件内容作为提示模板字符串
    """
    # 如果不是绝对路径，则相对于项目根目录
    if not os.path.isabs(file_path):
        project_root = _get_project_root()
        file_path = os.path.join(project_root, file_path)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if not content:
                logger.warning(f"提示文件为空: {file_path}")
                return DEFAULT_REFINE_PROMPT
            return content
    except FileNotFoundError:
        logger.warning(f"提示文件未找到: {file_path}，使用默认提示")
        return DEFAULT_REFINE_PROMPT
    except Exception as e:
        logger.warning(f"读取提示文件失败: {e}，使用默认提示")
        return DEFAULT_REFINE_PROMPT


# 用于基于规则降噪的默认噪声模式
DEFAULT_NOISE_PATTERNS = [
    # 多个空格（但保留换行符）
    (r"  +", " "),
    # 多个换行符
    (r"\n\n+", "\n\n"),
    # 页眉模式（PDF 中常见）- 在空格折叠之前应用
    (r"Page \d+", ""),
    # 标题下划线模式（例如 "Title\n====="）
    (r"\n=+\n", "\n"),
]

# 默认精炼提示（当文件不可用时使用）
DEFAULT_REFINE_PROMPT = """You are a text refiner. Clean and normalize the following text chunk.
Remove any artifacts like page numbers, headers, footers, or formatting noise.
Keep the actual content intact. Return only the cleaned text.

Input:
{chunk_text}

Output:"""

# 默认提示文件路径
DEFAULT_PROMPT_FILE = "config/prompts/chunk_refinement.txt"


class ChunkRefiner(BaseTransform):
    """通过基于规则的降噪和可选 LLM 精炼块的转换。

    精炼器应用：
    1. 基于规则的噪声移除（空格、页眉、页脚）
    2. 可选的 LLM 精炼以获得更好的清理效果

    Attributes:
        config: 转换配置。
        noise_patterns: 用于噪声移除的正则表达式模式列表。
        refine_prompt: LLM 精炼的提示模板。
    """

    def __init__(
        self,
        config: Optional[TransformConfig] = None,
        noise_patterns: Optional[List[tuple]] = None,
        refine_prompt: Optional[str] = None,
        llm_client: Optional[Any] = None,
        prompt_file: Optional[str] = None
    ):
        """初始化 ChunkRefiner。

        Args:
            config: 可选的 TransformConfig。
            noise_patterns: 可选的（模式，替换）元组列表。
            refine_prompt: 可选的 LLM 提示模板（优先级高于 prompt_file）。
            llm_client: 可选的 LLM 客户端用于精炼。
            prompt_file: 可选的提示文件路径（当 refine_prompt 未指定时使用）。
        """
        super().__init__(
            enabled=config.enabled if config else True,
            use_llm=config.use_llm if config else False
        )
        self.config = config or TransformConfig()
        self.noise_patterns = noise_patterns or DEFAULT_NOISE_PATTERNS
        self.llm_client = llm_client

        # 加载提示模板：refine_prompt > prompt_file > 默认文件 > 内置默认
        if refine_prompt:
            self.refine_prompt = refine_prompt
        elif prompt_file:
            self.refine_prompt = _load_prompt_from_file(prompt_file)
        else:
            # 默认从 config/prompts/chunk_refinement.txt 加载
            self.refine_prompt = _load_prompt_from_file(DEFAULT_PROMPT_FILE)

        self._prompt_file = prompt_file or DEFAULT_PROMPT_FILE

    def transform(self, chunk: Chunk) -> Chunk:
        """通过移除噪声和可选的 LLM 精炼来转换块。

        Args:
            chunk: 要转换的块。

        Returns:
            带有清理文本的转换后块。
        """
        if not self.enabled:
            return chunk

        # 创建副本以避免修改原始块
        refined_chunk = Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata.copy(),
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset
        )

        # 第 1 步：基于规则的降噪
        refined_chunk = self._apply_rule_denoising(refined_chunk)

        # 第 2 步：可选的 LLM 精炼
        if self.use_llm and self.llm_client:
            refined_chunk = self._apply_llm_refinement(refined_chunk)

        return refined_chunk

    def _apply_rule_denoising(self, chunk: Chunk) -> Chunk:
        """应用基于规则的噪声移除。

        Args:
            chunk: 要降噪的块。

        Returns:
            降噪后的块。
        """
        text = chunk.text
        original_len = len(text)

        for pattern in self.noise_patterns:
            if len(pattern) == 2:
                regex_pattern, replacement = pattern
                flags = 0
            else:
                regex_pattern, replacement, flags = pattern

            text = re.sub(regex_pattern, replacement, text, flags=flags)

        # 如果文本改变则更新块
        if len(text) != original_len:
            chunk.text = text
            chunk.metadata["denoised"] = True
            chunk.metadata["original_length"] = original_len
            chunk.metadata["denoised_length"] = len(text)

        return chunk

    def _apply_llm_refinement(self, chunk: Chunk) -> Chunk:
        """应用基于 LLM 的精炼并在失败时回退。

        Args:
            chunk: 要精炼的块。

        Returns:
            LLM 精炼后的块，或在 LLM 失败时的回退结果。
        """
        try:
            prompt = self.refine_prompt.format(chunk_text=chunk.text)
            response = self.llm_client.generate(prompt)

            if response and response.strip():
                refined_text = response.strip()
                chunk.text = refined_text
                chunk.metadata["llm_refined"] = True
                self._log_transform(chunk.id, "llm_refine")
                return chunk
            else:
                return self._create_fallback_result(chunk, "llm_empty_response", transform_name="chunk_refiner")

        except Exception as e:
            logger.warning(f"LLM 精炼失败 for chunk {chunk.id}: {e}")
            return self._create_fallback_result(chunk, f"llm_error:{str(e)}", transform_name="chunk_refiner")

    def transform_batch(self, chunks: List[Chunk]) -> List[Chunk]:
        """批量转换块。

        Args:
            chunks: 要转换的块列表。

        Returns:
            转换后的块列表。
        """
        return [self.transform(chunk) for chunk in chunks]


class ChunkRefinerFactory:
    """用于创建 ChunkRefiner 实例的工厂类。"""

    @staticmethod
    def create(
        use_llm: bool = False,
        llm_client: Optional[Any] = None,
        custom_prompt: Optional[str] = None,
        prompt_file: Optional[str] = None
    ) -> ChunkRefiner:
        """创建 ChunkRefiner 实例。

        Args:
            use_llm: 是否使用 LLM 精炼。
            llm_client: 可选的 LLM 客户端实例。
            custom_prompt: 可选的自定义精炼提示（优先级高于 prompt_file）。
            prompt_file: 可选的提示文件路径。

        Returns:
            配置好的 ChunkRefiner 实例。
        """
        config = TransformConfig(
            enabled=True,
            use_llm=use_llm
        )

        return ChunkRefiner(
            config=config,
            refine_prompt=custom_prompt,
            llm_client=llm_client,
            prompt_file=prompt_file
        )

    @staticmethod
    def create_with_fallback(
        llm_client: Optional[Any] = None,
        custom_prompt: Optional[str] = None,
        prompt_file: Optional[str] = None
    ) -> ChunkRefiner:
        """创建在 LLM 失败时回退到规则的 ChunkRefiner。

        Args:
            llm_client: 可选的 LLM 客户端。
            custom_prompt: 可选的自定义提示。
            prompt_file: 可选的提示文件路径。

        Returns:
            启用 LLM 和回退处理的 ChunkRefiner。
        """
        return ChunkRefinerFactory.create(
            use_llm=True,
            llm_client=llm_client,
            custom_prompt=custom_prompt,
            prompt_file=prompt_file
        )