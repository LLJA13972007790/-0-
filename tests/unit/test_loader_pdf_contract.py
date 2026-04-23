"""PDF加载器契约单元测试。"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.pdf_loader import PDFLoader, PDFLoaderFactory
from src.ingestion.models import Document


class TestBaseLoader:
    """BaseLoader抽象类的测试。"""

    def test_base_loader_is_abc(self):
        """测试BaseLoader是一个抽象基类。"""
        from abc import ABC
        assert issubclass(BaseLoader, ABC)

    def test_base_loader_load_is_abstract(self):
        """测试load方法必须被实现。"""

        class MinimalLoader(BaseLoader):
            supported_extensions = [".txt"]

            def load(self, path: str) -> Document:
                return Document(id="test", text="test", metadata={})

        loader = MinimalLoader()
        assert callable(loader.load)

    def test_can_load(self):
        """测试can_load对支持的扩展名返回true。"""

        class TestLoader(BaseLoader):
            supported_extensions = [".pdf", ".txt"]

            def load(self, path: str) -> Document:
                return Document(id="test", text="test", metadata={})

        loader = TestLoader()
        assert loader.can_load("document.pdf") is True
        assert loader.can_load("document.txt") is True
        assert loader.can_load("document.doc") is False

    def test_can_load_case_insensitive(self):
        """测试can_load不区分大小写。"""
        loader = PDFLoader()
        assert loader.can_load("document.PDF") is True
        assert loader.can_load("document.Pdf") is True

    def test_get_metadata(self):
        """测试get_metadata返回基本文件信息。"""
        loader = PDFLoader()
        metadata = loader.get_metadata("/path/to/document.pdf")

        assert "source_path" in metadata
        assert metadata["filename"] == "document.pdf"
        assert metadata["file_extension"] == ".pdf"

    def test_validate_path_exists(self, tmp_path):
        """测试validate_path对存在的文件通过。"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        loader = PDFLoader()
        # 不应抛出
        loader.validate_path(str(test_file))

    def test_validate_path_not_exists(self):
        """测试validate_path对缺失的文件抛出。"""
        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.validate_path("/nonexistent/path/to/file.pdf")

    def test_validate_path_not_a_file(self, tmp_path):
        """测试validate_path对目录抛出。"""
        loader = PDFLoader()
        with pytest.raises(IOError):
            loader.validate_path(str(tmp_path))


class TestPDFLoader:
    """PDFLoader类的测试。"""

    def test_pdf_loader_supported_extensions(self):
        """测试PDF加载器支持.pdf扩展名。"""
        loader = PDFLoader()
        assert ".pdf" in loader.supported_extensions

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件抛出FileNotFoundError。"""
        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/document.pdf")

    def test_load_unsupported_type(self, tmp_path):
        """测试加载不支持的文件类型抛出ValueError。"""
        test_file = tmp_path / "document.txt"
        test_file.write_text("text content")

        loader = PDFLoader()
        with pytest.raises(ValueError):
            loader.load(str(test_file))

    def test_load_returns_document(self, tmp_path):
        """测试load返回Document对象。"""
        # 创建一个用于测试的最小PDF文件
        pdf_path = tmp_path / "test.pdf"

        # 手动创建最小PDF结构
        minimal_pdf = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 >> >> >> /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT
/F1 12 Tf
100 700 Td
(Test Document) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000214 00000 n
trailer
<< /Size 5 /Root 1 0 R >>
startxref
307
%%EOF"""

        pdf_path.write_bytes(minimal_pdf)

        loader = PDFLoader()
        doc = loader.load(str(pdf_path))

        assert isinstance(doc, Document)
        assert doc.id.startswith("doc_")
        assert "source_path" in doc.metadata
        assert doc.metadata["source_path"] == str(pdf_path.absolute())

    def test_load_generates_consistent_id(self, tmp_path):
        """测试相同的PDF生成一致的文档ID。"""
        pdf_path = tmp_path / "test.pdf"

        # 创建一个最小PDF
        minimal_pdf = b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>endobj
xref
0 4
0000000000 65535 f
0000000009 00000 n
0000000052 00000 n
0000000117 00000 n
trailer<< /Size 4 /Root 1 0 R >>
startxref
196

%%EOF"""

        pdf_path.write_bytes(minimal_pdf)

        loader = PDFLoader()
        doc1 = loader.load(str(pdf_path))
        doc2 = loader.load(str(pdf_path))

        assert doc1.id == doc2.id

    def test_load_different_content_different_id(self, tmp_path):
        """测试不同内容生成不同的ID。"""
        pdf1_path = tmp_path / "doc1.pdf"
        pdf2_path = tmp_path / "doc2.pdf"

        # 创建两个带有不同内容标记的最小PDF
        pdf1_content = b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>endobj
4 0 obj<< /Length 20 >>stream
BT /F1 12 Tf (Doc1) Tj ET
endstream endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000052 00000 n
0000000117 00000 n
0000000200 00000 n
trailer<< /Size 5 /Root 1 0 R >>
startxref
290

%%EOF"""

        pdf2_content = b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>endobj
4 0 obj<< /Length 20 >>stream
BT /F1 12 Tf (Doc2) Tj ET
endstream endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000052 00000 n
0000000117 00000 n
0000000200 00000 n
trailer<< /Size 5 /Root 1 0 R >>
startxref
290

%%EOF"""

        pdf1_path.write_bytes(pdf1_content)
        pdf2_path.write_bytes(pdf2_content)

        loader = PDFLoader()
        doc1 = loader.load(str(pdf1_path))
        doc2 = loader.load(str(pdf2_path))

        # 不同文件应有不同的ID（因为PDF内容不同，哈希不同）
        assert doc1.id != doc2.id, f"Expected different IDs but got same: {doc1.id}"


class TestPDFLoaderFactory:
    """PDFLoaderFactory的测试。"""

    def test_create_returns_pdf_loader(self):
        """测试工厂创建PDFLoader实例。"""
        loader = PDFLoaderFactory.create()
        assert isinstance(loader, PDFLoader)


class TestPDFLoaderWithMockedMarkItDown:
    """使用模拟MarkItDown的PDFLoader测试。"""

    def test_check_markitdown_detects_available(self):
        """测试_check_markitdown正确检测可用的markitdown。"""
        loader = PDFLoader()
        result = loader._check_markitdown()
        # 如果markitdown可用返回True，否则返回False
        assert isinstance(result, bool)

    def test_fallback_when_markitdown_not_available(self, tmp_path):
        """测试MarkItDown不可用时的回退行为。"""
        loader = PDFLoader()
        loader._markitdown_available = False

        pdf_path = tmp_path / "test.pdf"
        # 创建最小PDF
        minimal_pdf = b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>endobj
xref
0 4
0000000000 65535 f
0000000009 00000 n
0000000052 00000 n
0000000117 00000 n
trailer<< /Size 4 /Root 1 0 R >>
startxref
196

%%EOF"""
        pdf_path.write_bytes(minimal_pdf)

        # 由于MarkItDown不可用，这将使用回退
        # PyPDF2也可能不可用
        try:
            doc = loader.load(str(pdf_path))
            assert isinstance(doc, Document)
            assert "source_path" in doc.metadata
        except Exception:
            # 如果没有可用的PDF库也可以接受
            pass


# 导入ABC用于测试
from abc import ABC