"""用于为块中的图像生成标题的图像标题转换。

此模块实现可选的基于 Vision LLM 的图像标题生成，
并在 Vision LLM 不可用时提供适当的回退处理。
"""

from typing import Optional, List, Dict, Any, List
import logging

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import BaseTransform, TransformConfig


logger = logging.getLogger(__name__)


# 默认图像标题提示
DEFAULT_CAPTION_PROMPT = """Describe this image in detail. Focus on:
- What is shown in the image
- Key objects and their relationships
- Any text or labels visible
- The overall context and setting

Be concise but informative, around 1-2 sentences."""


class ImageCaptioner(BaseTransform):
    """为块中的图像生成标题的转换。

    标题器：
    1. 检测块元数据中的图像引用
    2. 在启用时使用 Vision LLM 生成标题
    3. 在禁用/不可用时回退到将图像标记为未处理

    Attributes:
        config: 转换配置。
        caption_prompt: 标题生成的提示模板。
        vision_llm: 用于图像标题的 Vision LLM 客户端。
    """

    def __init__(
        self,
        config: Optional[TransformConfig] = None,
        caption_prompt: Optional[str] = None,
        vision_llm: Optional[Any] = None
    ):
        """初始化 ImageCaptioner。

        Args:
            config: 可选的 TransformConfig。
            caption_prompt: 标题的提示模板。
            vision_llm: 可选的 Vision LLM 客户端。
        """
        super().__init__(
            enabled=config.enabled if config else True,
            use_llm=config.use_llm if config else False
        )
        self.config = config or TransformConfig()
        self.caption_prompt = caption_prompt or DEFAULT_CAPTION_PROMPT
        self.vision_llm = vision_llm

    def transform(self, chunk: Chunk) -> Chunk:
        """通过为其图像生成标题来转换块。

        Args:
            chunk: 要转换的块。

        Returns:
            带有元数据中的图像标题的转换后块。
        """
        if not self.enabled:
            return self._mark_unprocessed(chunk)

        # 创建副本以避免修改原始块
        caption_chunk = Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata.copy(),
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset
        )

        # 检查图像引用
        image_refs = self._get_image_refs(caption_chunk)

        if not image_refs:
            # 没有要标题的图像
            return caption_chunk

        if self.use_llm and self.vision_llm:
            caption_chunk = self._generate_captions(caption_chunk, image_refs)
        else:
            # Vision LLM 未启用，标记为未处理
            caption_chunk = self._mark_unprocessed(caption_chunk, image_refs)

        return caption_chunk

    def _get_image_refs(self, chunk: Chunk) -> List[str]:
        """从块元数据中提取图像引用。

        Args:
            chunk: 要从中提取图像的块。

        Returns:
            图像引用 ID/路径的列表。
        """
        metadata = chunk.metadata

        # 查找各种格式的 image_refs
        if "image_refs" in metadata:
            refs = metadata["image_refs"]
            if isinstance(refs, list):
                return refs
            elif isinstance(refs, str):
                return [refs]

        if "images" in metadata:
            imgs = metadata["images"]
            if isinstance(imgs, list):
                return [img.get("id", img) if isinstance(img, dict) else img for img in imgs]
            elif isinstance(imgs, str):
                return [imgs]

        return []

    def _generate_captions(self, chunk: Chunk, image_refs: List[str]) -> Chunk:
        """使用 Vision LLM 为图像生成标题。

        Args:
            chunk: 包含图像的块。
            image_refs: 图像引用列表。

        Returns:
            在元数据中添加了标题的块。
        """
        captions = {}
        failed_refs = []

        for image_ref in image_refs:
            try:
                caption = self._call_vision_llm(image_ref)
                if caption:
                    captions[image_ref] = caption
                else:
                    failed_refs.append(image_ref)
            except Exception as e:
                logger.warning(f"为 {image_ref} 生成标题失败: {e}")
                failed_refs.append(image_ref)

        if captions:
            chunk.metadata["image_captions"] = captions
            chunk.metadata["has_generated_captions"] = True

        if failed_refs:
            chunk.metadata["has_unprocessed_images"] = True
            chunk.metadata["unprocessed_image_refs"] = failed_refs

        return chunk

    def _call_vision_llm(self, image_ref: str) -> Optional[str]:
        """调用 Vision LLM 为图像生成标题。

        Args:
            image_ref: 图像的引用/路径。

        Returns:
            生成的标题，如果生成失败则返回 None。
        """
        try:
            # 使用图像引用构建完整提示
            prompt = f"{self.caption_prompt}\n\nImage: {image_ref}"

            # 调用 vision LLM
            response = self.vision_llm.generate(
                prompt=prompt,
                image_path=image_ref
            )

            if response and response.strip():
                return response.strip()
            return None

        except Exception as e:
            logger.warning(f"Vision LLM 调用失败 for {image_ref}: {e}")
            raise

    def _mark_unprocessed(
        self,
        chunk: Chunk,
        image_refs: Optional[List[str]] = None
    ) -> Chunk:
        """将块标记为包含未处理的图像。

        Args:
            chunk: 要标记的块。
            image_refs: 可选的图像引用列表。

        Returns:
            在元数据中标记了未处理图像的块。
        """
        refs = image_refs or self._get_image_refs(chunk)

        if refs:
            chunk.metadata["has_unprocessed_images"] = True
            chunk.metadata["unprocessed_image_refs"] = refs

        return chunk

    def transform_batch(self, chunks: List[Chunk]) -> List[Chunk]:
        """批量转换块。

        Args:
            chunks: 要转换的块列表。

        Returns:
            转换后的块列表。
        """
        return [self.transform(chunk) for chunk in chunks]


class ImageCaptionerFactory:
    """用于创建 ImageCaptioner 实例的工厂类。"""

    @staticmethod
    def create(
        use_vision_llm: bool = False,
        vision_llm: Optional[Any] = None,
        custom_prompt: Optional[str] = None
    ) -> ImageCaptioner:
        """创建 ImageCaptioner 实例。

        Args:
            use_vision_llm: 是否使用 Vision LLM 进行标题生成。
            vision_llm: 可选的 Vision LLM 客户端实例。
            custom_prompt: 可选的自定义标题提示。

        Returns:
            配置好的 ImageCaptioner 实例。
        """
        config = TransformConfig(
            enabled=True,
            use_llm=use_vision_llm
        )

        return ImageCaptioner(
            config=config,
            caption_prompt=custom_prompt,
            vision_llm=vision_llm
        )

    @staticmethod
    def create_disabled() -> ImageCaptioner:
        """创建禁用的 ImageCaptioner（当图像处理关闭时）。

        Returns:
            禁用的 ImageCaptioner 实例。
        """
        config = TransformConfig(enabled=False)
        return ImageCaptioner(config=config)