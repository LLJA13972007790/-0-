"""文件完整性检查（SHA256）的单元测试。"""

import pytest
import tempfile
import os
import json
from pathlib import Path

from src.libs.loader.file_integrity import (
    FileIntegrityChecker,
    compute_sha256,
    should_skip,
    mark_success,
)


class TestComputeSha256:
    """compute_sha256 函数的测试。"""

    def test_compute_sha256_empty_file(self, tmp_path):
        """测试空文件的 SHA256 计算。"""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")

        hash1 = compute_sha256(str(empty_file))
        hash2 = compute_sha256(str(empty_file))

        assert hash1 == hash2
        assert len(hash1) == 64  # SHA256 生成 64 个十六进制字符

    def test_compute_sha256_consistency(self, tmp_path):
        """测试相同文件一致地产生相同哈希。"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello, World!")

        hash1 = compute_sha256(str(test_file))
        hash2 = compute_sha256(str(test_file))
        hash3 = compute_sha256(str(test_file))

        assert hash1 == hash2 == hash3

    def test_compute_sha256_different_content(self, tmp_path):
        """测试不同内容产生不同哈希。"""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"

        file1.write_text("Content A")
        file2.write_text("Content B")

        hash1 = compute_sha256(str(file1))
        hash2 = compute_sha256(str(file2))

        assert hash1 != hash2

    def test_compute_sha256_large_file(self, tmp_path):
        """测试较大文件的 SHA256 计算。"""
        large_file = tmp_path / "large.txt"
        content = "A" * 10000
        large_file.write_text(content)

        hash_result = compute_sha256(str(large_file))

        assert len(hash_result) == 64
        # 验证它是有效的十六进制字符串
        assert all(c in "0123456789abcdef" for c in hash_result)

    def test_compute_sha256_file_not_found(self):
        """测试缺失文件抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            compute_sha256("/nonexistent/path/to/file.txt")


class TestFileIntegrityChecker:
    """FileIntegrityChecker 类的测试。"""

    def test_checker_initialization(self, tmp_path):
        """测试使用自定义缓存路径的检查器初始化。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        assert checker.cache_path == cache_file
        assert checker.get_processed_hashes() == set()

    def test_checker_default_cache_path(self):
        """测试检查器在未指定时使用默认缓存路径。"""
        checker = FileIntegrityChecker()
        assert checker.cache_path is not None

    def test_mark_and_should_skip(self, tmp_path):
        """测试将哈希标记为成功然后跳过。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        test_hash = "abc123def456"

        # 最初不应跳过
        assert checker.should_skip(test_hash) is False

        # 标记为成功
        checker.mark_success(test_hash)

        # 现在应该跳过
        assert checker.should_skip(test_hash) is True

    def test_should_skip_unprocessed(self, tmp_path):
        """测试 should_skip 对未处理的哈希返回 False。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        unprocessed_hash = "unprocessed_hash_123"
        assert checker.should_skip(unprocessed_hash) is False

    def test_clear_cache(self, tmp_path):
        """测试清除缓存。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        checker.mark_success("hash1")
        checker.mark_success("hash2")
        assert len(checker.get_processed_hashes()) == 2

        checker.clear_cache()
        assert checker.get_processed_hashes() == set()

    def test_remove_hash(self, tmp_path):
        """测试从已处理集合中移除特定哈希。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        checker.mark_success("hash_to_remove")
        assert checker.should_skip("hash_to_remove") is True

        checker.remove_hash("hash_to_remove")
        assert checker.should_skip("hash_to_remove") is False

    def test_persistence_across_instances(self, tmp_path):
        """测试在使用相同缓存路径创建新检查器实例时缓存持久化。"""
        cache_file = tmp_path / "cache.json"

        checker1 = FileIntegrityChecker(cache_path=str(cache_file))
        checker1.mark_success("persistent_hash")

        # 使用相同缓存路径创建新检查器实例
        checker2 = FileIntegrityChecker(cache_path=str(cache_file))

        assert checker2.should_skip("persistent_hash") is True

    def test_get_processed_hashes_returns_copy(self, tmp_path):
        """测试 get_processed_hashes 返回副本而非原始对象。"""
        cache_file = tmp_path / "cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        checker.mark_success("hash1")
        hashes = checker.get_processed_hashes()

        hashes.add("tampered_hash")
        assert "tampered_hash" not in checker.get_processed_hashes()


class TestModuleLevelFunctions:
    """模块级便捷函数的测试。"""

    def test_module_compute_sha256(self, tmp_path):
        """测试模块级 compute_sha256 函数。"""
        test_file = tmp_path / "module_test.txt"
        test_file.write_text("Module test")

        hash_result = compute_sha256(str(test_file))
        assert len(hash_result) == 64

    def test_module_should_skip_initially_false(self):
        """测试模块级 should_skip 最初返回 False。"""
        # 注意：此测试可能受之前测试运行的影响
        # 使用此测试的唯一哈希
        unique_hash = f"unique_test_hash_{os.getpid()}"
        result = should_skip(unique_hash)
        assert result is False

    def test_module_mark_success(self):
        """测试模块级 mark_success 函数。"""
        unique_hash = f"unique_mark_{os.getpid()}"
        mark_success(unique_hash)
        assert should_skip(unique_hash) is True


class TestIntegration:
    """使用真实文件进行文件完整性检查的集成测试。"""

    def test_full_workflow(self, tmp_path):
        """测试完整工作流：计算哈希、检查跳过、标记成功。"""
        cache_file = tmp_path / "workflow_cache.json"
        checker = FileIntegrityChecker(cache_path=str(cache_file))

        # 创建测试文件
        test_file = tmp_path / "workflow_test.txt"
        test_file.write_text("Workflow test content")

        # 计算哈希
        file_hash = checker.compute_sha256(str(test_file))

        # 最初不应跳过
        assert checker.should_skip(file_hash) is False

        # 处理文件（标记为成功）
        checker.mark_success(file_hash)

        # 现在应该跳过
        assert checker.should_skip(file_hash) is True

        # 验证缓存文件已创建
        assert cache_file.exists()

        # 验证缓存内容
        with open(cache_file, "r") as f:
            data = json.load(f)
            assert file_hash in data["processed_hashes"]

    def test_same_content_different_path_same_hash(self, tmp_path):
        """测试不同文件中的相同内容产生相同哈希。"""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"

        same_content = "Identical content"
        file1.write_text(same_content)
        file2.write_text(same_content)

        checker = FileIntegrityChecker()

        hash1 = checker.compute_sha256(str(file1))
        hash2 = checker.compute_sha256(str(file2))

        assert hash1 == hash2

        # 标记一个应该导致另一个也被跳过
        #（因为它们具有相同哈希）
        assert checker.should_skip(hash1) is False
        checker.mark_success(hash1)
        assert checker.should_skip(hash2) is True