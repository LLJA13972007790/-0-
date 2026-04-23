"""PDFLoader 集中式仓储测试。

测试验证：
1. PDFLoader 使用 PyMuPDF 加载带图片的 PDF
2. 图片存储到 extracted_images/{pdf_hash}/images/
3. manifest.json 记录 PDF 和图片信息
4. Document.metadata["images"] 包含图片引用信息
5. Markdown 中包含图片引用标记
"""

import os
import json
import shutil
from pathlib import Path

import pytest

from src.libs.loader.pdf_loader import PDFLoader, PDFLoaderFactory
from src.ingestion.models import Document


# 测试数据路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
TESTS_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "sample_documents"
EXTRACTED_IMAGES_ROOT = PROJECT_ROOT / "extracted_images"

PDF_WITH_IMAGE_PATH = str(TESTS_ROOT / "pdf_with_image.pdf")
TEST_PDF_PATH = str(TESTS_ROOT / "TEST.pdf")


@pytest.fixture(autouse=True)
def cleanup_extracted_images():
    """测试前后清理 extracted_images 目录。"""
    # 测试前清理
    if EXTRACTED_IMAGES_ROOT.exists():
        shutil.rmtree(EXTRACTED_IMAGES_ROOT)
    EXTRACTED_IMAGES_ROOT.mkdir(parents=True, exist_ok=True)

    yield

    # 测试后不清理，保留图片供检查


@pytest.fixture
def loader():
    """创建 PDFLoader 实例。"""
    return PDFLoader(
        extract_images=True,
        images_output_dir=str(EXTRACTED_IMAGES_ROOT)
    )


class TestPDFLoaderImageExtraction:
    """PDFLoader 图片提取测试。"""

    def test_load_pdf_with_single_image(self, loader):
        """测试加载包含单张图片的 PDF。"""
        print("\n" + "=" * 60)
        print("测试：加载包含单张图片的 PDF (pdf_with_image.pdf)")
        print("=" * 60)

        # 加载 PDF
        doc = loader.load(PDF_WITH_IMAGE_PATH)

        # 验证 Document 基本属性
        assert doc.id.startswith("doc_"), f"Document ID 应以 'doc_' 开头: {doc.id}"
        assert len(doc.text) > 0, "Document text 不应为空"
        assert "pdf_hash" in doc.metadata, "metadata 应包含 pdf_hash"
        assert "images" in doc.metadata, "metadata 应包含 images"

        print(f"\n[1] Document 基本信息:")
        print(f"    ID: {doc.id}")
        print(f"    Text length: {len(doc.text)}")
        print(f"    PDF hash: {doc.metadata['pdf_hash']}")

        # 验证图片信息
        images = doc.metadata["images"]
        print(f"\n[2] 图片信息:")
        print(f"    图片数量: {len(images)}")

        assert len(images) == 1, f"应提取到 1 张图片，实际: {len(images)}"

        img = images[0]
        print(f"    - filename: {img['filename']}")
        print(f"    - page: {img['page']}")
        print(f"    - path: {img['path']}")
        print(f"    - relative_path: {img['relative_path']}")
        print(f"    - width: {img['width']}, height: {img['height']}")

        # 验证图片文件存在
        img_path = Path(img['path'])
        assert img_path.exists(), f"图片文件应存在: {img['path']}"
        assert img_path.stat().st_size > 0, "图片文件不应为空"

        # 验证 Markdown 中包含图片引用
        print(f"\n[3] Markdown 内容:")
        print("-" * 40)
        print(doc.text)
        print("-" * 40)

        assert "!" in doc.text, "Markdown 应包含图片引用标记 !"
        assert f"({img['filename']})" in doc.text, \
            f"Markdown 应包含图片文件名引用: {img['filename']}"

        # 验证 manifest.json
        pdf_hash = doc.metadata['pdf_hash']
        manifest_path = EXTRACTED_IMAGES_ROOT / pdf_hash / "manifest.json"
        print(f"\n[4] Manifest 文件:")
        print(f"    路径: {manifest_path}")
        assert manifest_path.exists(), f"manifest.json 应存在: {manifest_path}"

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        print(f"    pdf_hash: {manifest['pdf_hash']}")
        print(f"    source_filename: {manifest['source_filename']}")
        print(f"    page_count: {manifest['page_count']}")
        print(f"    images count: {len(manifest['images'])}")

        assert manifest["pdf_hash"] == pdf_hash
        assert manifest["source_filename"] == "pdf_with_image.pdf"
        assert len(manifest["images"]) == 1

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_load_test_pdf_with_multiple_pages_and_images(self, loader):
        """测试加载包含多页多张图片的 PDF (TEST.pdf)。"""
        print("\n" + "=" * 60)
        print("测试：加载多页多图的 PDF (TEST.pdf)")
        print("=" * 60)

        # 加载 PDF
        doc = loader.load(TEST_PDF_PATH)

        print(f"\n[1] Document 基本信息:")
        print(f"    ID: {doc.id}")
        print(f"    Text length: {len(doc.text)}")
        print(f"    PDF hash: {doc.metadata['pdf_hash']}")
        print(f"    Page count: {doc.metadata.get('page_count', 0)}")

        # 验证图片信息
        images = doc.metadata["images"]
        print(f"\n[2] 图片信息:")
        print(f"    图片数量: {len(images)}")

        assert len(images) == 2, f"应提取到 2 张图片，实际: {len(images)}"

        # 验证图片来自不同页面
        page_numbers = set(img['page'] for img in images)
        print(f"    图片所在页面: {sorted(page_numbers)}")
        assert len(page_numbers) == 2, "图片应来自不同页面"

        # 验证图片文件存在
        for img in images:
            img_path = Path(img['path'])
            assert img_path.exists(), f"图片文件应存在: {img['path']}"
            print(f"    - {img['filename']}: {img_path.exists()}")

        # 验证 Markdown 中包含所有图片引用
        print(f"\n[3] Markdown 内容:")
        print("-" * 40)
        print(doc.text[:500])
        print("-" * 40)

        for img in images:
            assert f"({img['filename']})" in doc.text, \
                f"Markdown 应包含图片引用: {img['filename']}"

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_metadata_contains_complete_image_info(self, loader):
        """测试 metadata 中包含完整的图片引用信息。"""
        print("\n" + "=" * 60)
        print("测试：验证 metadata 中图片信息的完整性")
        print("=" * 60)

        doc = loader.load(PDF_WITH_IMAGE_PATH)
        images = doc.metadata["images"]

        required_fields = [
            "index", "page", "filename", "path", "relative_path",
            "width", "height", "ext", "md_ref"
        ]

        for img in images:
            print(f"\n图片信息:")
            for field in required_fields:
                assert field in img, f"图片信息应包含 '{field}'"
                print(f"    {field}: {img[field]}")

            # 验证字段类型
            assert isinstance(img['index'], int)
            assert isinstance(img['page'], int)
            assert isinstance(img['width'], int)
            assert isinstance(img['height'], int)

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_same_pdf_produces_same_hash(self, loader):
        """测试相同 PDF 产生相同的哈希值。"""
        print("\n" + "=" * 60)
        print("测试：相同 PDF 产生相同的哈希值（幂等性）")
        print("=" * 60)

        doc1 = loader.load(PDF_WITH_IMAGE_PATH)
        doc2 = loader.load(PDF_WITH_IMAGE_PATH)

        hash1 = doc1.metadata['pdf_hash']
        hash2 = doc2.metadata['pdf_hash']

        print(f"    第一次加载 hash: {hash1}")
        print(f"    第二次加载 hash: {hash2}")

        assert hash1 == hash2, "相同 PDF 应产生相同的哈希值"
        assert doc1.id == doc2.id, "相同 PDF 应产生相同的文档 ID"

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_different_pdfs_produce_different_hashes(self, loader):
        """测试不同 PDF 产生不同的哈希值。"""
        print("\n" + "=" * 60)
        print("测试：不同 PDF 产生不同的哈希值")
        print("=" * 60)

        doc1 = loader.load(PDF_WITH_IMAGE_PATH)
        doc2 = loader.load(TEST_PDF_PATH)

        hash1 = doc1.metadata['pdf_hash']
        hash2 = doc2.metadata['pdf_hash']

        print(f"    pdf_with_image.pdf hash: {hash1}")
        print(f"    TEST.pdf hash: {hash2}")

        assert hash1 != hash2, "不同 PDF 应产生不同的哈希值"

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_factory_create(self):
        """测试工厂类创建 PDFLoader。"""
        print("\n" + "=" * 60)
        print("测试：PDFLoaderFactory 创建实例")
        print("=" * 60)

        loader1 = PDFLoaderFactory.create()
        assert loader1._extract_images is True

        loader2 = PDFLoaderFactory.create(extract_images=False)
        assert loader2._extract_images is False

        custom_path = str(EXTRACTED_IMAGES_ROOT / "custom")
        loader3 = PDFLoaderFactory.create(
            extract_images=True,
            images_output_dir=custom_path
        )
        assert str(loader3._images_root) == custom_path

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)


class TestStorageStructure:
    """存储结构测试。"""

    def test_storage_directory_structure(self, loader):
        """测试存储目录结构。"""
        print("\n" + "=" * 60)
        print("测试：存储目录结构")
        print("=" * 60)

        doc = loader.load(PDF_WITH_IMAGE_PATH)
        pdf_hash = doc.metadata['pdf_hash']

        # 验证目录结构
        storage_dir = EXTRACTED_IMAGES_ROOT / pdf_hash
        images_dir = storage_dir / "images"
        manifest_path = storage_dir / "manifest.json"

        print(f"\n存储结构:")
        print(f"    storage_dir: {storage_dir.exists()}")
        print(f"    images_dir: {images_dir.exists()}")
        print(f"    manifest.json: {manifest_path.exists()}")

        assert storage_dir.exists()
        assert images_dir.exists()
        assert manifest_path.exists()

        # 验证图片数量
        image_files = list(images_dir.glob("*"))
        print(f"\n图片文件数量: {len(image_files)}")
        for f in image_files:
            print(f"    - {f.name}")

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)

    def test_get_storage_info(self, loader):
        """测试 get_storage_info 方法。"""
        print("\n" + "=" * 60)
        print("测试：get_storage_info 方法")
        print("=" * 60)

        doc = loader.load(PDF_WITH_IMAGE_PATH)

        info = loader.get_storage_info(PDF_WITH_IMAGE_PATH)

        print(f"\n存储信息:")
        for key, value in info.items():
            if key != "manifest":
                print(f"    {key}: {value}")

        assert info["exists"] is True
        assert "manifest" in info
        assert info["pdf_hash"] == doc.metadata["pdf_hash"]

        print("\n" + "=" * 60)
        print("测试通过！")
        print("=" * 60)


def run_manual_test():
    """手动运行测试（不使用 pytest）。"""
    print("\n" + "#" * 60)
    print("# PDFLoader 图片提取完整测试")
    print("#" * 60)

    # 清理并创建 loader
    if EXTRACTED_IMAGES_ROOT.exists():
        shutil.rmtree(EXTRACTED_IMAGES_ROOT)
    EXTRACTED_IMAGES_ROOT.mkdir(parents=True, exist_ok=True)

    loader = PDFLoader(
        extract_images=True,
        images_output_dir=str(EXTRACTED_IMAGES_ROOT)
    )

    # 测试 1: 单图 PDF
    print("\n" + "=" * 60)
    print("测试 1: pdf_with_image.pdf (单图)")
    print("=" * 60)

    doc1 = loader.load(PDF_WITH_IMAGE_PATH)
    print(f"\nDocument ID: {doc1.id}")
    print(f"Text length: {len(doc1.text)}")
    print(f"PDF hash: {doc1.metadata['pdf_hash']}")
    print(f"Images count: {len(doc1.metadata['images'])}")

    if doc1.metadata['images']:
        img = doc1.metadata['images'][0]
        print(f"\nImage info:")
        print(f"    filename: {img['filename']}")
        print(f"    page: {img['page']}")
        print(f"    path: {img['path']}")
        print(f"    relative_path: {img['relative_path']}")
        print(f"    md_ref: {img['md_ref']}")

    print(f"\nMarkdown output:")
    print("-" * 40)
    print(doc1.text)
    print("-" * 40)

    # 测试 2: 多图 PDF
    print("\n" + "=" * 60)
    print("测试 2: TEST.pdf (多图)")
    print("=" * 60)

    doc2 = loader.load(TEST_PDF_PATH)
    print(f"\nDocument ID: {doc2.id}")
    print(f"Text length: {len(doc2.text)}")
    print(f"PDF hash: {doc2.metadata['pdf_hash']}")
    print(f"Images count: {len(doc2.metadata['images'])}")

    for i, img in enumerate(doc2.metadata['images']):
        print(f"\nImage {i}:")
        print(f"    filename: {img['filename']}")
        print(f"    page: {img['page']}")
        print(f"    path: {img['path']}")

    print(f"\nMarkdown output:")
    print("-" * 40)
    print(doc2.text)
    print("-" * 40)

    # 验证存储结构
    print("\n" + "=" * 60)
    print("存储结构验证")
    print("=" * 60)

    for pdf_name in ["pdf_with_image", "TEST"]:
        info = loader.get_storage_info(
            str(TESTS_ROOT / f"{pdf_name}.pdf")
        )
        print(f"\n{pdf_name}.pdf:")
        print(f"    exists: {info['exists']}")
        print(f"    storage_dir: {info['storage_dir']}")

    print("\n" + "#" * 60)
    print("# 测试完成!")
    print("#" * 60)


if __name__ == "__main__":
    run_manual_test()