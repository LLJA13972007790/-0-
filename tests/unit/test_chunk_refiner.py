"""ChunkRefiner转换单元测试。

此模块测试ChunkRefiner的基于规则的去噪和可选的LLM精炼功能。

C5阶段验收标准：
- 规则模式：能去掉空白/页眉页脚样式噪声
- LLM模式：在配置启用LLM时，会对chunk文本进行重写
- 降级行为：LLM调用失败时回退到规则结果
- 提示加载：prompt从config/prompts/chunk_refinement.txt文件加载
"""

import pytest
from unittest.mock import Mock, MagicMock
import re
import os
import tempfile

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import TransformConfig
from src.ingestion.transform.chunk_refiner import (
    ChunkRefiner,
    ChunkRefinerFactory,
    DEFAULT_NOISE_PATTERNS,
    DEFAULT_REFINE_PROMPT,
    DEFAULT_PROMPT_FILE,
    _load_prompt_from_file,
)


class TestChunkRefinerRuleBased:
    """ChunkRefiner中基于规则的去噪测试。"""

    def test_denoising_removes_extra_whitespace(self):
        """测试多余的空白被压缩。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="test_001",
            text="This   is    a    test.",
            metadata={}
        )

        result = refiner.transform(chunk)

        assert result.text == "This is a test."

    def test_denoising_removes_trailing_whitespace(self):
        """测试行尾的空白被移除。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="test_002",
            text="Line one  \nLine two  \nLine three  ",
            metadata={}
        )

        result = refiner.transform(chunk)

        assert "  " not in result.text
        assert "\n" in result.text

    def test_denoising_removes_multiple_newlines(self):
        """测试多个换行符被压缩。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="test_003",
            text="Paragraph one.\n\n\n\nParagraph two.",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 最多应有2个换行符
        assert "\n\n\n" not in result.text

    def test_denoising_removes_page_headers(self):
        """测试页面标题模式被移除。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="test_004",
            text="Page 1\nThis is the actual content.\nPage 2\nMore content here.",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 页码应被移除
        assert "Page 1" not in result.text
        assert "Page 2" not in result.text
        # 但内容应保留
        assert "actual content" in result.text

    def test_denoising_preserves_content(self):
        """测试实际内容被保留。"""
        refiner = ChunkRefiner()

        original_text = "This is the important content. It has meaning."
        chunk = Chunk(
            id="test_005",
            text=original_text,
            metadata={}
        )

        result = refiner.transform(chunk)

        assert "important content" in result.text
        assert "meaning" in result.text

    def test_denoising_sets_metadata_flag(self):
        """测试去噪设置元数据标志。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="test_006",
            text="Text   with    whitespace.",
            metadata={}
        )

        result = refiner.transform(chunk)

        assert result.metadata.get("denoised") is True

    def test_disabled_refiner_returns_original(self):
        """测试禁用的refiner返回未更改的块。"""
        config = TransformConfig(enabled=False)
        refiner = ChunkRefiner(config=config)

        original_text = "Original   text."
        chunk = Chunk(
            id="test_007",
            text=original_text,
            metadata={}
        )

        result = refiner.transform(chunk)

        assert result.text == original_text

    def test_denoising_with_custom_patterns(self):
        """测试使用自定义噪声模式进行去噪。"""
        custom_patterns = [
            (r"\[REMOVE\]", ""),  # 移除[REMOVE]标记
        ]
        refiner = ChunkRefiner(noise_patterns=custom_patterns)

        chunk = Chunk(
            id="test_008",
            text="Before [REMOVE] after [REMOVE] end.",
            metadata={}
        )

        result = refiner.transform(chunk)

        assert "[REMOVE]" not in result.text
        assert "Before" in result.text
        assert "end" in result.text


class TestChunkRefinerLLM:
    """ChunkRefiner中基于LLM的精炼测试。"""

    def test_llm_refinement_called_when_enabled(self):
        """测试当use_llm为True时调用LLM。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "精炼的文本内容。"

        config = TransformConfig(use_llm=True)
        refiner = ChunkRefiner(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_001",
            text="原始文本。",
            metadata={}
        )

        result = refiner.transform(chunk)

        mock_llm.generate.assert_called_once()
        assert result.metadata.get("llm_refined") is True

    def test_llm_refinement_uses_custom_prompt(self):
        """测试LLM精炼使用自定义提示。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "精炼。"

        custom_prompt = "自定义提示: {chunk_text}"
        config = TransformConfig(use_llm=True)
        refiner = ChunkRefiner(
            config=config,
            llm_client=mock_llm,
            refine_prompt=custom_prompt
        )

        chunk = Chunk(
            id="test_llm_002",
            text="测试块。",
            metadata={}
        )

        refiner.transform(chunk)

        # 验证提示用块文本格式化
        call_args = mock_llm.generate.call_args[0][0]
        assert "测试块" in call_args

    def test_llm_fallback_on_error(self):
        """测试LLM错误时回退到基于规则的结果。"""
        mock_llm = Mock()
        mock_llm.generate.side_effect = Exception("LLM不可用")

        config = TransformConfig(use_llm=True)
        refiner = ChunkRefiner(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_003",
            text="文本    带    多余    空格。",
            metadata={}
        )

        # 不应抛出，应回退
        result = refiner.transform(chunk)

        # 基于规则的去噪仍应应用（多个空格被压缩）
        assert "文本 带 多余 空格。" == result.text
        # 应设置回退元数据
        assert "transform_fallback" in result.metadata

    def test_llm_fallback_on_empty_response(self):
        """测试LLM返回空响应时回退到基于规则的结果。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = ""  # 空响应

        config = TransformConfig(use_llm=True)
        refiner = ChunkRefiner(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_004",
            text="文本    带    多余    空格。",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 基于规则的去噪仍应应用
        assert "文本 带 多余 空格。" == result.text
        assert result.metadata.get("transform_fallback") == "llm_empty_response"

    def test_no_llm_when_disabled(self):
        """测试当use_llm为False时不调用LLM。"""
        mock_llm = Mock()
        mock_llm.generate.return_value = "不应被调用"

        config = TransformConfig(use_llm=False)
        refiner = ChunkRefiner(config=config, llm_client=mock_llm)

        chunk = Chunk(
            id="test_llm_005",
            text="文本    带    多余    空格。",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 基于规则的去噪仍应工作
        assert "文本 带 多余 空格。" == result.text
        # 但不应调用LLM
        mock_llm.generate.assert_not_called()


class TestChunkRefinerBatch:
    """批量转换测试。"""

    def test_transform_batch(self):
        """测试多个块的批量转换。"""
        refiner = ChunkRefiner()

        chunks = [
            Chunk(id="batch_001", text="文本    一。", metadata={}),
            Chunk(id="batch_002", text="文本    二。", metadata={}),
            Chunk(id="batch_003", text="文本    三。", metadata={}),
        ]

        results = refiner.transform_batch(chunks)

        assert len(results) == 3
        # 检查多个空格被压缩
        assert results[0].text == "文本 一。"
        assert results[1].text == "文本 二。"
        assert results[2].text == "文本 三。"

    def test_transform_batch_preserves_ids(self):
        """测试批量转换保留块ID。"""
        refiner = ChunkRefiner()

        chunks = [
            Chunk(id="id_001", text="一。", metadata={}),
            Chunk(id="id_002", text="二。", metadata={}),
        ]

        results = refiner.transform_batch(chunks)

        assert [r.id for r in results] == ["id_001", "id_002"]


class TestChunkRefinerFactory:
    """ChunkRefinerFactory测试。"""

    def test_create_default(self):
        """测试工厂创建带默认值的refiner。"""
        refiner = ChunkRefinerFactory.create()

        assert isinstance(refiner, ChunkRefiner)
        assert refiner.enabled is True
        assert refiner.use_llm is False

    def test_create_with_llm(self):
        """测试工厂创建启用LLM的refiner。"""
        mock_llm = Mock()
        refiner = ChunkRefinerFactory.create(use_llm=True, llm_client=mock_llm)

        assert refiner.use_llm is True
        assert refiner.llm_client is mock_llm

    def test_create_with_custom_prompt(self):
        """测试工厂创建带自定义提示的refiner。"""
        custom_prompt = "自定义: {chunk_text}"
        refiner = ChunkRefinerFactory.create(custom_prompt=custom_prompt)

        assert refiner.refine_prompt == custom_prompt

    def test_create_with_fallback(self):
        """测试工厂创建带回退行为的refiner。"""
        mock_llm = Mock()
        refiner = ChunkRefinerFactory.create_with_fallback(llm_client=mock_llm)

        assert refiner.use_llm is True
        assert refiner.llm_client is mock_llm


class TestChunkRefinerEdgeCases:
    """ChunkRefiner边缘情况测试。"""

    def test_empty_chunk(self):
        """测试空块文本的处理。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="empty_001",
            text="",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 不应崩溃，返回空块
        assert result.text == ""

    def test_chunk_with_only_noise(self):
        """测试完全是噪声的块。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="noise_001",
            text="   \n\n   \n",
            metadata={}
        )

        result = refiner.transform(chunk)

        # 应压缩为单个空格或空
        assert result.text in [" ", ""] or not result.text.strip()

    def test_metadata_preserved(self):
        """测试原始元数据被保留。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="meta_001",
            text="一些    文本。",
            metadata={"custom_key": "custom_value", "page": 1}
        )

        result = refiner.transform(chunk)

        assert result.metadata.get("custom_key") == "custom_value"
        assert result.metadata.get("page") == 1
        assert result.metadata.get("denoised") is True

    def test_offset_fields_preserved(self):
        """测试偏移字段在转换过程中被保留。"""
        refiner = ChunkRefiner()

        chunk = Chunk(
            id="offset_001",
            text="一些    文本。",
            metadata={},
            start_offset=100,
            end_offset=115
        )

        result = refiner.transform(chunk)

        assert result.start_offset == 100
        assert result.end_offset == 115


# ============================================================================
# C5阶段测试：验证prompt从文件加载
# ============================================================================

class TestChunkRefinerPromptLoading:
    """测试ChunkRefiner的prompt文件加载功能。

    C5阶段核心要求：prompt应该从config/prompts/chunk_refinement.txt加载，
    而不是硬编码在代码中。
    """

    def test_default_prompt_loaded_from_file(self):
        """测试：默认情况下从config/prompts/chunk_refinement.txt加载prompt。

        验证点：
        1. 默认创建的ChunkRefiner应该从文件加载prompt
        2. 加载的prompt应该包含占位符{chunk_text}
        """
        refiner = ChunkRefiner()

        # 验证prompt包含占位符
        assert "{chunk_text}" in refiner.refine_prompt, \
            "prompt应该包含{chunk_text}占位符"

    def test_load_prompt_from_custom_file(self):
        """测试：从自定义文件加载prompt。

        验证点：
        1. 可以通过prompt_file参数指定自定义文件
        2. 加载的prompt应该是文件内容
        """
        # 创建临时prompt文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("自定义提示模板: {chunk_text}")
            temp_file = f.name

        try:
            refiner = ChunkRefiner(prompt_file=temp_file)

            # 验证prompt是文件内容
            assert refiner.refine_prompt == "自定义提示模板: {chunk_text}", \
                f"prompt应该是文件内容，实际: {refiner.refine_prompt}"
        finally:
            os.unlink(temp_file)

    def test_custom_prompt_overrides_file(self):
        """测试：自定义prompt参数优先于prompt_file。

        验证点：
        1. 当同时指定refine_prompt和prompt_file时
        2. refine_prompt应该被使用
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("文件中的提示")
            temp_file = f.name

        try:
            refiner = ChunkRefiner(
                refine_prompt="自定义提示",
                prompt_file=temp_file
            )

            # 验证使用的是refine_prompt而不是文件内容
            assert refiner.refine_prompt == "自定义提示", \
                f"refine_prompt应该优先于prompt_file"
        finally:
            os.unlink(temp_file)

    def test_load_prompt_from_nonexistent_file_uses_default(self):
        """测试：从不存在的文件加载时使用内置默认prompt。

        验证点：
        1. 当prompt_file指定的文件不存在时
        2. 应该回退到内置的DEFAULT_REFINE_PROMPT
        """
        refiner = ChunkRefiner(prompt_file="/nonexistent/path/prompt.txt")

        # 验证使用默认prompt
        assert refiner.refine_prompt == DEFAULT_REFINE_PROMPT, \
            "文件不存在时应使用内置默认prompt"

    def test_factory_with_prompt_file(self):
        """测试：工厂方法支持prompt_file参数。

        验证点：
        1. ChunkRefinerFactory.create()支持prompt_file参数
        2. 创建的实例正确加载指定的prompt文件
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("工厂方法加载的prompt: {chunk_text}")
            temp_file = f.name

        try:
            refiner = ChunkRefinerFactory.create(prompt_file=temp_file)

            assert refiner.refine_prompt == "工厂方法加载的prompt: {chunk_text}", \
                "工厂方法应该正确加载prompt文件"
        finally:
            os.unlink(temp_file)

    def test_factory_create_with_fallback_prompt_file(self):
        """测试：create_with_fallback方法支持prompt_file参数。

        验证点：
        1. create_with_fallback()支持prompt_file参数
        2. LLM启用时仍然使用加载的prompt
        """
        mock_llm = Mock()
        mock_llm.generate.return_value = "LLM精炼结果"

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("Fallback提示: {chunk_text}")
            temp_file = f.name

        try:
            refiner = ChunkRefinerFactory.create_with_fallback(
                llm_client=mock_llm,
                prompt_file=temp_file
            )

            # 验证prompt正确加载
            assert refiner.refine_prompt == "Fallback提示: {chunk_text}"
            # 验证LLM启用
            assert refiner.use_llm is True
            assert refiner.llm_client is mock_llm
        finally:
            os.unlink(temp_file)

    def test_llm_refinement_uses_loaded_prompt(self):
        """测试：LLM精炼使用从文件加载的prompt。

        验证点：
        1. LLM精炼时使用的prompt来自文件
        2. prompt正确包含chunk_text
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("文件prompt测试: {chunk_text}")
            temp_file = f.name

        try:
            mock_llm = Mock()
            mock_llm.generate.return_value = "精炼结果"

            config = TransformConfig(use_llm=True)
            refiner = ChunkRefiner(
                config=config,
                llm_client=mock_llm,
                prompt_file=temp_file
            )

            chunk = Chunk(
                id="test_prompt",
                text="原始    文本。",
                metadata={}
            )

            result = refiner.transform(chunk)

            # 验证LLM被调用
            mock_llm.generate.assert_called_once()

            # 验证传递给LLM的prompt包含文件内容
            call_args = mock_llm.generate.call_args[0][0]
            assert "文件prompt测试" in call_args, \
                f"LLM应该收到来自文件的prompt，实际: {call_args}"
            assert "原始" in call_args, \
                f"LLM应该收到原始文本，实际: {call_args}"
        finally:
            os.unlink(temp_file)

    def test_default_prompt_file_constant_exists(self):
        """测试：DEFAULT_PROMPT_FILE常量正确定义。

        验证点：
        1. DEFAULT_PROMPT_FILE常量存在
        2. 指向正确的配置文件路径
        """
        assert DEFAULT_PROMPT_FILE == "config/prompts/chunk_refinement.txt", \
            f"DEFAULT_PROMPT_FILE应该指向config/prompts/chunk_refinement.txt，实际: {DEFAULT_PROMPT_FILE}"

    def test_load_prompt_from_file_function(self):
        """测试：_load_prompt_from_file函数正确加载文件。

        验证点：
        1. 能够成功加载存在的文件
        2. 返回文件内容作为prompt
        """
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("测试文件内容: {chunk_text}")
            temp_file = f.name

        try:
            prompt = _load_prompt_from_file(temp_file)
            assert prompt == "测试文件内容: {chunk_text}", \
                f"应该返回文件内容，实际: {prompt}"
        finally:
            os.unlink(temp_file)

    def test_load_prompt_from_relative_path(self):
        """测试：_load_prompt_from_file支持相对路径。

        验证点：
        1. 相对路径会被解析为相对于项目根目录
        2. 能够加载config/prompts/chunk_refinement.txt
        """
        # 使用默认的相对路径
        prompt = _load_prompt_from_file(DEFAULT_PROMPT_FILE)

        # 验证返回的内容包含预期内容
        assert len(prompt) > 0, "应该返回非空内容"
        assert "{chunk_text}" in prompt, "应该包含占位符"
