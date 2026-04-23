"""ImageStorage单元测试。"""

import pytest
import os
import tempfile


from src.ingestion.storage.image_storage import (
    ImageStorage,
    ImageStorageFactory,
    ImageRecord,
)


class TestImageStorage:
    """ImageStorage测试。"""

    def test_save_and_retrieve(self, tmp_path):
        """测试保存和检索图像。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        image_data = b"\x89PNG\r\n\x1a\n\x00image data"
        record = storage.save_image(
            image_data=image_data,
            original_ref="/path/to/image.png",
            collection="test_collection"
        )

        assert isinstance(record, ImageRecord)
        assert record.image_id.startswith("img_")
        assert os.path.exists(record.stored_path)

    def test_get_image_path(self, tmp_path):
        """测试通过ID获取图像路径。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        image_data = b"image bytes content"
        record = storage.save_image(
            image_data=image_data,
            original_ref="image.jpg",
            collection="test_collection"
        )

        path = storage.get_image_path(record.image_id)

        assert path is not None
        assert os.path.exists(path)

    def test_get_image_path_nonexistent(self, tmp_path):
        """测试获取不存在图像的路径。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        path = storage.get_image_path("nonexistent_id")

        assert path is None

    def test_get_image_record(self, tmp_path):
        """测试获取完整图像记录。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        image_data = b"test image"
        original_ref = "/original/path/image.png"
        record = storage.save_image(
            image_data=image_data,
            original_ref=original_ref,
            collection="my_collection"
        )

        retrieved = storage.get_image_record(record.image_id)

        assert retrieved is not None
        assert retrieved.image_id == record.image_id
        assert retrieved.original_ref == original_ref
        assert retrieved.collection == "my_collection"

    def test_delete_image(self, tmp_path):
        """测试删除图像。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        image_data = b"image to delete"
        record = storage.save_image(
            image_data=image_data,
            original_ref="delete_me.png",
            collection="test"
        )

        # 图像应存在
        assert storage.get_image_path(record.image_id) is not None

        # 删除
        result = storage.delete_image(record.image_id)

        assert result is True
        assert storage.get_image_path(record.image_id) is None

    def test_delete_nonexistent(self, tmp_path):
        """测试删除不存在的图像。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        result = storage.delete_image("nonexistent")

        assert result is False

    def test_list_images(self, tmp_path):
        """测试列出图像。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        # 添加图像到不同集合
        storage.save_image(b"img1", original_ref="a.png", collection="col1")
        storage.save_image(b"img2", original_ref="b.png", collection="col1")
        storage.save_image(b"img3", original_ref="c.png", collection="col2")

        all_images = storage.list_images()
        col1_images = storage.list_images(collection="col1")
        col2_images = storage.list_images(collection="col2")

        assert len(all_images) == 3
        assert len(col1_images) == 2
        assert len(col2_images) == 1

    def test_save_same_content_same_id(self, tmp_path):
        """测试相同内容和相同original_ref产生相同ID。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        image_data = b"identical content"

        record1 = storage.save_image(
            image_data=image_data,
            original_ref="same_ref.png",
            collection="test"
        )
        record2 = storage.save_image(
            image_data=image_data,
            original_ref="same_ref.png",
            collection="test"
        )

        # 相同内容且相同original_ref应产生相同ID
        assert record1.image_id == record2.image_id

    def test_different_content_different_id(self, tmp_path):
        """测试不同内容产生不同ID。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        record1 = storage.save_image(
            image_data=b"content A",
            original_ref="same_ref.png",
            collection="test"
        )
        record2 = storage.save_image(
            image_data=b"content B",
            original_ref="same_ref.png",
            collection="test"
        )

        assert record1.image_id != record2.image_id

    def test_clear_collection(self, tmp_path):
        """测试清除集合中的所有图像。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        storage.save_image(b"img1", original_ref="a.png", collection="to_clear")
        storage.save_image(b"img2", original_ref="b.png", collection="to_clear")
        storage.save_image(b"img3", original_ref="c.png", collection="other")

        deleted = storage.clear_collection("to_clear")

        assert deleted == 2
        assert len(storage.list_images(collection="to_clear")) == 0
        assert len(storage.list_images(collection="other")) == 1

    def test_custom_image_id(self, tmp_path):
        """测试使用自定义图像ID保存。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        custom_id = "my_custom_img_id"
        record = storage.save_image(
            image_data=b"image data",
            original_ref="ref.png",
            collection="test",
            image_id=custom_id
        )

        assert record.image_id == custom_id
        assert storage.get_image_path(custom_id) is not None


class TestImageStorageFactory:
    """ImageStorageFactory测试。"""

    def test_create_default(self):
        """测试工厂创建带默认值的存储。"""
        storage = ImageStorageFactory.create()

        assert isinstance(storage, ImageStorage)

    def test_create_custom_dir(self, tmp_path):
        """测试工厂创建带自定义目录的存储。"""
        storage = ImageStorageFactory.create(storage_dir=str(tmp_path))

        assert isinstance(storage, ImageStorage)
        assert storage.storage_dir == str(tmp_path)


class TestImageStorageEdgeCases:
    """ImageStorage边缘情况测试。"""

    def test_save_empty_data(self, tmp_path):
        """测试保存空图像数据。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        record = storage.save_image(
            image_data=b"",
            original_ref="empty.png",
            collection="test"
        )

        assert record is not None
        assert os.path.exists(record.stored_path)

    def test_extension_from_jpeg(self, tmp_path):
        """测试从JPEG路径提取扩展名。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        record = storage.save_image(
            image_data=b"fake jpeg",
            original_ref="/path/to/photo.jpeg",
            collection="test"
        )

        assert record.stored_path.endswith(".jpeg")

    def test_extension_from_no_ext(self, tmp_path):
        """测试没有扩展名时使用默认扩展名。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        record = storage.save_image(
            image_data=b"no extension",
            original_ref="/path/to/weird_file",
            collection="test"
        )

        assert record.stored_path.endswith(".png")

    def test_persistence_across_instances(self, tmp_path):
        """测试图像映射在存储实例间持久化。"""
        # 保存第一个图像
        storage1 = ImageStorage(storage_dir=str(tmp_path))
        record1 = storage1.save_image(
            image_data=b"persistent image",
            original_ref="persist.png",
            collection="test"
        )

        # 使用相同目录创建新实例
        storage2 = ImageStorage(storage_dir=str(tmp_path))

        # 应能找到图像
        path = storage2.get_image_path(record1.image_id)
        assert path is not None

    def test_multiple_collections_same_filename(self, tmp_path):
        """测试将相同文件名保存到不同集合。"""
        storage = ImageStorage(storage_dir=str(tmp_path))

        record1 = storage.save_image(
            image_data=b"content",
            original_ref="image.png",
            collection="collection_a"
        )
        record2 = storage.save_image(
            image_data=b"content",
            original_ref="image.png",
            collection="collection_b"
        )

        # 相同内容 = 相同ID
        assert record1.image_id == record2.image_id

        # 但在不同路径
        assert record1.stored_path != record2.stored_path
        assert "collection_a" in record1.stored_path
        assert "collection_b" in record2.stored_path