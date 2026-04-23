"""使用 SHA256 哈希进行文件完整性检查。

此模块提供文件哈希功能，用于检测更改和支持增量摄入（跳过未更改的文件）。
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Set


# 用于跟踪已处理文件哈希的默认缓存文件路径
DEFAULT_CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "cache", "processing", "file_hashes.json")


class FileIntegrityChecker:
    """管理文件完整性检查和跳过检测。

    此类为文件计算 SHA256 哈希并跟踪哪些文件已成功处理，
    从而实现增量摄入。

    Attributes:
        cache_path: 存储已处理文件哈希的 JSON 文件路径。
    """

    def __init__(self, cache_path: Optional[str] = None):
        """初始化文件完整性检查器。

        Args:
            cache_path: 缓存文件的可选自定义路径。
                       默认为 `cache/processing/file_hashes.json`。
        """
        self.cache_path = Path(cache_path) if cache_path else Path(DEFAULT_CACHE_PATH)
        self._processed_hashes: Set[str] = set()
        self._load_cache()

    def _load_cache(self) -> None:
        """从缓存文件加载已处理的哈希。"""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._processed_hashes = set(data.get("processed_hashes", []))
            except (json.JSONDecodeError, IOError):
                self._processed_hashes = set()

    def _save_cache(self) -> None:
        """将已处理的哈希保存到缓存文件。"""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump({"processed_hashes": list(self._processed_hashes)}, f, indent=2)

    def compute_sha256(self, path: str) -> str:
        """计算文件的 SHA256 哈希。

        Args:
            path: 要哈希的文件的路径。

        Returns:
            SHA256 哈希作为十六进制字符串。

        Raises:
            FileNotFoundError: 如果文件不存在。
            IOError: 如果文件无法读取。
        """
        sha256_hash = hashlib.sha256()
        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(f"文件未找到: {path}")

        with open(file_path, "rb") as f:
            # 分块读取以高效处理大文件
            for chunk in iter(lambda: f.read(8192), b""):
                sha256_hash.update(chunk)

        return sha256_hash.hexdigest()

    def should_skip(self, file_hash: str) -> bool:
        """根据哈希检查是否应跳过文件。

        如果文件之前已成功处理（其哈希在已处理集合中），则应跳过该文件。

        Args:
            file_hash: 文件的 SHA256 哈希。

        Returns:
            如果文件应被跳过（已处理）则返回 True，否则返回 False。
        """
        return file_hash in self._processed_hashes

    def mark_success(self, file_hash: str) -> None:
        """将文件哈希标记为成功处理。

        这会将哈希添加到已处理集合并持久化缓存。

        Args:
            file_hash: 要标记为成功的 SHA256 哈希。
        """
        self._processed_hashes.add(file_hash)
        self._save_cache()

    def clear_cache(self) -> None:
        """清除缓存中的所有已处理哈希。"""
        self._processed_hashes.clear()
        self._save_cache()

    def remove_hash(self, file_hash: str) -> None:
        """从已处理集合中移除哈希（例如，强制重新处理）。

        Args:
            file_hash: 要移除的 SHA256 哈希。
        """
        self._processed_hashes.discard(file_hash)
        self._save_cache()

    def get_processed_hashes(self) -> Set[str]:
        """获取所有已处理文件哈希的集合。

        Returns:
            已处理 SHA256 哈希的集合。
        """
        return self._processed_hashes.copy()


# 使用默认检查器实例的模块级便捷函数
_default_checker: Optional[FileIntegrityChecker] = None


def get_checker() -> FileIntegrityChecker:
    """获取或创建默认的 FileIntegrityChecker 实例。"""
    global _default_checker
    if _default_checker is None:
        _default_checker = FileIntegrityChecker()
    return _default_checker


def compute_sha256(path: str) -> str:
    """计算文件的 SHA256 哈希。

    Args:
        path: 要哈希的文件的路径。

    Returns:
        SHA256 哈希作为十六进制字符串。
    """
    return get_checker().compute_sha256(path)


def should_skip(file_hash: str) -> bool:
    """根据哈希检查是否应跳过文件。

    Args:
        file_hash: 文件的 SHA256 哈希。

    Returns:
        如果文件应被跳过则返回 True，否则返回 False。
    """
    return get_checker().should_skip(file_hash)


def mark_success(file_hash: str) -> None:
    """将文件哈希标记为成功处理。

    Args:
        file_hash: 要标记为成功的 SHA256 哈希。
    """
    get_checker().mark_success(file_hash)