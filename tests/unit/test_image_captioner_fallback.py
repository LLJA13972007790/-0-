"""ImageCaptioner转换单元测试。"""

import pytest
from unittest.mock import Mock, MagicMock

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import TransformConfig
from src.ingestion.transform.image_captioner import (
    ImageCaptioner,
    ImageCaptionerFactory,
    DEFAULT_CAPTION_PROMPT,
)


class TestImageCaptionerEnableMode:
    """启用Vision LLM模式的ImageCaptioner测试。"""

    def test_generates_caption_when_enabled(self):
        """测试启用Vision LLM时生成标题。"""
        mock_vision = Mock()
        mock_vision.generate.return_value = "海上日落。"

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="img_001",
            text="带图像的内容。",
            metadata={"image_refs": ["image1.png"]}
        )

        result = captioner.transform(chunk)

        mock_vision.generate.assert_called_once()
        assert "image_captions" in result.metadata
        assert result.metadata["image_captions"]["image1.png"] == "海上日落。"

    def test_generates_multiple_captions(self):
        """测试多个图像的标题生成。"""
        mock_vision = Mock()
        mock_vision.generate.side_effect = [
            "图像1的标题",
            "图像2的标题"
        ]

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="img_002",
            text="带图像的内容。",
            metadata={"image_refs": ["img1.jpg", "img2.jpg"]}
        )

        result = captioner.transform(chunk)

        assert len(result.metadata["image_captions"]) == 2
        assert "img1.jpg" in result.metadata["image_captions"]
        assert "img2.jpg" in result.metadata["image_captions"]

    def test_calls_vision_llm_with_correct_params(self):
        """测试Vision LLM使用正确参数调用。"""
        mock_vision = Mock()
        mock_vision.generate.return_value = "测试标题"

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(
            config=config,
            vision_llm=mock_vision,
            caption_prompt="自定义提示: {chunk_text}"
        )

        chunk = Chunk(
            id="img_003",
            text="这里的内容。",
            metadata={"image_refs": ["test.png"]}
        )

        captioner.transform(chunk)

        call_args = mock_vision.generate.call_args
        assert "test.png" in str(call_args)

    def test_marks_unprocessed_on_llm_error(self):
        """测试LLM失败时图像被标记为未处理。"""
        mock_vision = Mock()
        mock_vision.generate.side_effect = Exception("Vision LLM错误")

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="img_004",
            text="内容。",
            metadata={"image_refs": ["error_img.png"]}
        )

        result = captioner.transform(chunk)

        assert result.metadata.get("has_unprocessed_images") is True
        assert "error_img.png" in result.metadata.get("unprocessed_image_refs", [])

    def test_marks_unprocessed_on_empty_response(self):
        """测试LLM返回空时图像被标记为未处理。"""
        mock_vision = Mock()
        mock_vision.generate.return_value = ""

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="img_005",
            text="内容。",
            metadata={"image_refs": ["empty_img.png"]}
        )

        result = captioner.transform(chunk)

        assert result.metadata.get("has_unprocessed_images") is True


class TestImageCaptionerFallbackMode:
    """ImageCaptioner回退行为测试。"""

    def test_disabled_marks_unprocessed(self):
        """测试禁用的captioner将图像标记为未处理。"""
        config = TransformConfig(enabled=False)
        captioner = ImageCaptioner(config=config)

        chunk = Chunk(
            id="fall_001",
            text="带图像的内容。",
            metadata={"image_refs": ["image1.png"]}
        )

        result = captioner.transform(chunk)

        assert result.metadata.get("has_unprocessed_images") is True
        assert "image1.png" in result.metadata.get("unprocessed_image_refs", [])

    def test_no_vision_llm_marks_unprocessed(self):
        """测试缺少Vision LLM将图像标记为未处理。"""
        config = TransformConfig(use_llm=True)  # 启用但没有LLM
        captioner = ImageCaptioner(config=config, vision_llm=None)

        chunk = Chunk(
            id="fall_002",
            text="内容。",
            metadata={"image_refs": ["img.png"]}
        )

        result = captioner.transform(chunk)

        assert result.metadata.get("has_unprocessed_images") is True

    def test_no_image_refs_unchanged(self):
        """测试没有图像引用的块未更改。"""
        captioner = ImageCaptioner()

        chunk = Chunk(
            id="fall_003",
            text="没有图像的内容。",
            metadata={}
        )

        result = captioner.transform(chunk)

        assert "has_unprocessed_images" not in result.metadata
        assert result.metadata.get("enriched") is None

    def test_preserves_image_refs(self):
        """测试回退模式下保留图像引用。"""
        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=None)

        chunk = Chunk(
            id="fall_004",
            text="内容。",
            metadata={"image_refs": ["img1.png", "img2.png"]}
        )

        result = captioner.transform(chunk)

        assert result.metadata.get("has_unprocessed_images") is True
        assert set(result.metadata.get("unprocessed_image_refs", [])) == {"img1.png", "img2.png"}

    def test_fallback_preserves_caption_metadata(self):
        """测试回退期间保留现有标题。"""
        mock_vision = Mock()
        mock_vision.generate.side_effect = Exception("错误")

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="fall_005",
            text="内容。",
            metadata={
                "image_refs": ["img.png"],
                "image_captions": {"img.png": "现有标题"}
            }
        )

        result = captioner.transform(chunk)

        # 保留现有标题，新的标记为未处理
        assert result.metadata.get("has_unprocessed_images") is True
        # 原始标题仍在
        assert result.metadata.get("image_captions", {}).get("img.png") == "现有标题"


class TestImageCaptionerFactory:
    """ImageCaptionerFactory测试。"""

    def test_create_enabled(self):
        """测试工厂创建启用的captioner。"""
        captioner = ImageCaptionerFactory.create(use_vision_llm=True)

        assert isinstance(captioner, ImageCaptioner)
        assert captioner.enabled is True
        assert captioner.use_llm is True

    def test_create_disabled(self):
        """测试工厂创建禁用的captioner。"""
        captioner = ImageCaptionerFactory.create_disabled()

        assert isinstance(captioner, ImageCaptioner)
        assert captioner.enabled is False

    def test_create_with_custom_prompt(self):
        """测试工厂创建带自定义提示的captioner。"""
        custom_prompt = "自定义: 描述这个图像。"
        captioner = ImageCaptionerFactory.create(custom_prompt=custom_prompt)

        assert captioner.caption_prompt == custom_prompt


class TestImageCaptionerEdgeCases:
    """ImageCaptioner边缘情况测试。"""

    def test_empty_image_refs_list(self):
        """测试空图像引用列表的处理。"""
        captioner = ImageCaptioner()

        chunk = Chunk(
            id="edge_001",
            text="内容。",
            metadata={"image_refs": []}
        )

        result = captioner.transform(chunk)

        assert "has_unprocessed_images" not in result.metadata

    def test_string_image_ref(self):
        """测试字符串图像引用（不是列表）的处理。"""
        mock_vision = Mock()
        mock_vision.generate.return_value = "标题"

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="edge_002",
            text="内容。",
            metadata={"image_refs": "single_image.png"}  # 字符串，不是列表
        )

        result = captioner.transform(chunk)

        assert "image_captions" in result.metadata

    def test_dict_images_metadata(self):
        """测试字典格式图像的处理。"""
        mock_vision = Mock()
        mock_vision.generate.return_value = "标题"

        config = TransformConfig(use_llm=True)
        captioner = ImageCaptioner(config=config, vision_llm=mock_vision)

        chunk = Chunk(
            id="edge_003",
            text="内容。",
            metadata={
                "images": [
                    {"id": "img1.png", "type": "png"},
                    {"id": "img2.png", "type": "png"}
                ]
            }
        )

        result = captioner.transform(chunk)

        assert "image_captions" in result.metadata

    def test_transform_batch(self):
        """测试批量转换。"""
        captioner = ImageCaptioner()

        chunks = [
            Chunk(id="batch_001", text="内容1。", metadata={"image_refs": ["img1.png"]}),
            Chunk(id="batch_002", text="内容2。", metadata={"image_refs": ["img2.png"]}),
        ]

        results = captioner.transform_batch(chunks)

        assert len(results) == 2
        assert all(r.metadata.get("has_unprocessed_images") is True for r in results)