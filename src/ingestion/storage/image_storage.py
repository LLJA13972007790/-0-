"""用于保存和管理提取图像的图像存储。

此模块实现图像存储功能，将图像保存到
文件系统并跟踪 image_id 到路径的映射。
"""

import os
import json
import uuid
import shutil
import hashlib
from dataclasses import dataclass
from typing import Optional, Dict, List
from pathlib import Path
import logging


logger = logging.getLogger(__name__)


# 默认存储目录
DEFAULT_IMAGE_DIR = "data/images"


@dataclass
class ImageRecord:
    """存储图像的记录。

    Attributes:
        image_id: 唯一图像标识符。
        original_ref: 图像的原始引用/路径。
        stored_path: 图像存储的路径。
        collection: 此图像所属的集合。
    """

    image_id: str
    original_ref: str
    stored_path: str
    collection: str


class ImageStorage:
    """提取图像的存储。

    此存储将图像保存到文件系统并维护
    从图像 ID 到存储路径的映射。

    Attributes:
        storage_dir: 图像存储的基础目录。
    """

    def __init__(self, storage_dir: str = DEFAULT_IMAGE_DIR):
        """初始化 ImageStorage。

        Args:
            storage_dir: 图像存储的基础目录。
        """
        self.storage_dir = storage_dir
        self._image_map: Dict[str, ImageRecord] = {}
        self._map_file = os.path.join(storage_dir, ".image_map.json")

        # 创建存储目录
        os.makedirs(storage_dir, exist_ok=True)

        # 如果存在则加载现有映射
        self._load_map()

    def _load_map(self) -> None:
        """从磁盘加载图像映射。"""
        if os.path.exists(self._map_file):
            try:
                with open(self._map_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._image_map = {
                        img_id: ImageRecord(**record)
                        for img_id, record in data.items()
                    }
            except Exception as e:
                logger.warning(f"加载图像映射失败: {e}")
                self._image_map = {}

    def _save_map(self) -> None:
        """将图像映射保存到磁盘。"""
        try:
            with open(self._map_file, "w", encoding="utf-8") as f:
                data = {
                    img_id: {
                        "image_id": record.image_id,
                        "original_ref": record.original_ref,
                        "stored_path": record.stored_path,
                        "collection": record.collection
                    }
                    for img_id, record in self._image_map.items()
                }
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"保存图像映射失败: {e}")

    def save_image(
        self,
        image_data: bytes,
        original_ref: str,
        collection: str,
        image_id: Optional[str] = None
    ) -> ImageRecord:
        """将图像保存到存储。

        Args:
            image_data: 原始图像字节。
            original_ref: 图像的原始引用/路径。
            collection: 集合名称。
            image_id: 可选的图像 ID（如果未提供则生成）。

        Returns:
            带有存储信息的 ImageRecord。
        """
        # 如果未提供则生成图像 ID
        if image_id is None:
            image_id = self._generate_image_id(original_ref, image_data)

        # 创建集合目录
        collection_dir = os.path.join(self.storage_dir, collection)
        os.makedirs(collection_dir, exist_ok=True)

        # 从原始引用确定文件扩展名或使用默认
        ext = self._get_extension(original_ref)
        stored_filename = f"{image_id}{ext}"
        stored_path = os.path.join(collection_dir, stored_filename)

        # 保存图像
        with open(stored_path, "wb") as f:
            f.write(image_data)

        # 创建记录
        record = ImageRecord(
            image_id=image_id,
            original_ref=original_ref,
            stored_path=stored_path,
            collection=collection
        )

        # 添加到映射
        self._image_map[image_id] = record
        self._save_map()

        logger.debug(f"将图像 {image_id} 保存到 {stored_path}")

        return record

    def get_image_path(self, image_id: str) -> Optional[str]:
        """获取图像的存储路径。

        Args:
            image_id: 图像的 ID。

        Returns:
            如果找到则返回存储路径，否则返回 None。
        """
        record = self._image_map.get(image_id)
        if record and os.path.exists(record.stored_path):
            return record.stored_path
        return None

    def get_image_record(self, image_id: str) -> Optional[ImageRecord]:
        """获取图像的完整记录。

        Args:
            image_id: 图像的 ID。

        Returns:
            如果找到则返回 ImageRecord，否则返回 None。
        """
        return self._image_map.get(image_id)

    def delete_image(self, image_id: str) -> bool:
        """从存储中删除图像。

        Args:
            image_id: 要删除的图像的 ID。

        Returns:
            如果删除则返回 True，如果未找到则返回 False。
        """
        record = self._image_map.get(image_id)
        if not record:
            return False

        # 如果存在则删除文件
        if os.path.exists(record.stored_path):
            os.remove(record.stored_path)

        # 从映射中移除
        del self._image_map[image_id]
        self._save_map()

        return True

    def list_images(self, collection: Optional[str] = None) -> List[str]:
        """列出所有图像 ID。

        Args:
            collection: 可选的集合过滤器。

        Returns:
            图像 ID 列表。
        """
        if collection:
            return [
                img_id for img_id, record in self._image_map.items()
                if record.collection == collection
            ]
        return list(self._image_map.keys())

    def _generate_image_id(self, original_ref: str, image_data: bytes) -> str:
        """生成唯一的图像 ID。

        Args:
            original_ref: 原始引用。
            image_data: 图像字节。

        Returns:
            唯一的图像 ID。
        """
        content_hash = hashlib.sha256(image_data).hexdigest()[:16]
        ref_hash = hashlib.md5(original_ref.encode()).hexdigest()[:8]
        return f"img_{ref_hash}_{content_hash}"

    def _get_extension(self, original_ref: str) -> str:
        """从原始引用获取文件扩展名。

        Args:
            original_ref: 原始引用/路径。

        Returns:
            带点的文件扩展名，或默认扩展名。
        """
        path = Path(original_ref)
        if path.suffix:
            return path.suffix.lower()
        return ".png"  # 默认

    def clear_collection(self, collection: str) -> int:
        """清除集合的所有图像。

        Args:
            collection: 集合名称。

        Returns:
            删除的图像数量。
        """
        image_ids = self.list_images(collection)
        deleted = 0

        for image_id in image_ids:
            if self.delete_image(image_id):
                deleted += 1

        return deleted


class ImageStorageFactory:
    """用于创建 ImageStorage 实例的工厂类。"""

    @staticmethod
    def create(storage_dir: str = DEFAULT_IMAGE_DIR) -> ImageStorage:
        """创建 ImageStorage 实例。

        Args:
            storage_dir: 图像存储的基础目录。

        Returns:
            配置好的 ImageStorage 实例。
        """
        return ImageStorage(storage_dir=storage_dir)