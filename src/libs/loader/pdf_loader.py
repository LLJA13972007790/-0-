"""PDF 文档加载器。

此模块提供从 PDF 文件提取文本和元数据的 PDF 加载器。
支持图片提取，采用集中式仓储管理（extracted_images/{pdf_hash}/）。

图片存储结构：
    extracted_images/
    └── {pdf_sha256_hash}/
        ├── images/
        │   ├── img_0.png
        │   └── img_1.jpeg
        └── manifest.json
"""

import os
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

from src.libs.loader.base_loader import BaseLoader
from src.ingestion.models import Document


class PDFLoader(BaseLoader):
    """PDF 文档的加载器。

    此加载器从 PDF 文件提取文本内容和元数据。
    使用 PyMuPDF 优先支持图片提取，采用集中式仓储管理。

    Attributes:
        supported_extensions: 支持的文件扩展名列表。
        images_output_dir: 图片存储根目录，默认为项目根目录下的 extracted_images。
    """

    supported_extensions = [".pdf"]

    def __init__(
        self,
        extract_images: bool = True,
        images_output_dir: Optional[str] = None
    ):
        """初始化 PDF 加载器。

        Args:
            extract_images: 是否提取PDF中的图片并生成markdown图片引用。
            images_output_dir: 图片存储根目录，
                默认为项目根目录的 extracted_images 子目录。
        """
        super().__init__()
        self._markitdown_available = self._check_markitdown()
        self._pymupdf_available = self._check_pymupdf()
        self._extract_images = extract_images

        # 确定图片存储根目录
        if images_output_dir:
            self._images_root = Path(images_output_dir)
        else:
            # 默认使用项目根目录下的 extracted_images
            self._images_root = self._get_project_root() / "extracted_images"

    def _get_project_root(self) -> Path:
        """获取项目根目录。"""
        # 假设此文件在 src/libs/loader/ 下
        current_file = Path(__file__).resolve()
        # src/libs/loader/pdf_loader.py -> project_root
        return current_file.parent.parent.parent.parent

    def _check_markitdown(self) -> bool:
        """检查 MarkItDown 是否可用。"""
        try:
            import markitdown
            return True
        except ImportError:
            return False

    def _check_pymupdf(self) -> bool:
        """检查 PyMuPDF 是否可用。"""
        try:
            import fitz
            return True
        except ImportError:
            return False

    def _compute_pdf_hash(self, path: str) -> str:
        """计算 PDF 文件的 SHA256 哈希值。

        Args:
            path: PDF 文件路径。

        Returns:
            SHA256 哈希字符串（十六进制）。
        """
        sha256_hash = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()

    def _get_image_storage_dir(self, pdf_hash: str) -> Path:
        """获取指定 PDF 的图片存储目录。

        Args:
            pdf_hash: PDF 文件的 SHA256 哈希值。

        Returns:
            图片存储目录路径。
        """
        return self._images_root / pdf_hash / "images"

    def load(self, path: str) -> Document:
        """从给定路径加载 PDF 文档。

        Args:
            path: PDF 文件的路径。

        Returns:
            包含文本内容和元数据的 Document 对象。

        Raises:
            FileNotFoundError: 如果 PDF 文件不存在。
            ValueError: 如果文件不是有效的 PDF。
            IOError: 如果读取 PDF 时出错。
        """
        self.validate_path(path)

        if not self.can_load(path):
            raise ValueError(f"不支持的文件类型: {path}")

        # 获取基本元数据
        metadata = self.get_metadata(path)

        # 计算 PDF 哈希值
        pdf_hash = self._compute_pdf_hash(path)
        metadata["pdf_hash"] = pdf_hash

        # 根据可用工具提取文本内容
        try:
            if self._extract_images and self._pymupdf_available:
                text, images_info = self._load_with_pymupdf(path, pdf_hash)
                metadata["images"] = images_info
            elif self._markitdown_available:
                text = self._load_with_markitdown(path)
                metadata["images"] = []
            else:
                text = self._load_fallback(path)
                metadata["images"] = []
        except Exception as e:
            # 记录错误到 metadata，继续执行（可能返回空文本）
            metadata["load_error"] = self._classify_error(e)
            metadata["load_error_detail"] = str(e)
            metadata["load_failed_at"] = self._get_failure_stage()
            text = ""
            metadata["images"] = []

        # 添加页数
        if "page_count" not in metadata:
            metadata["page_count"] = self._get_page_count(path)

        # 创建文档
        doc = Document(
            id=self._generate_document_id(path, text, pdf_hash),
            text=text,
            metadata=metadata
        )

        return doc

    def _classify_error(self, error: Exception) -> str:
        """将错误分类为标准错误类型。"""
        error_str = str(error).lower()
        if isinstance(error, FileNotFoundError):
            return "file_not_found"
        elif "corrupt" in error_str or "invalid" in error_str:
            return "corrupt_file"
        elif "password" in error_str or "encrypt" in error_str:
            return "encrypted"
        elif "markitdown" in error_str:
            return "markitdown_failed"
        elif "pypdf" in error_str or "fitz" in error_str or "mupdf" in error_str:
            return "pymupdf_failed"
        else:
            return "parse_failed"

    def _get_failure_stage(self) -> str:
        """获取当前失败阶段标识。"""
        if self._extract_images and self._pymupdf_available:
            return "pymupdf"
        elif self._markitdown_available:
            return "markitdown"
        else:
            return "pypdf2_fallback"

    def _load_with_markitdown(self, path: str) -> str:
        """使用 MarkItDown 加载 PDF（不支持图片提取）。"""
        try:
            from markitdown import MarkItDown
            md = MarkItDown()
            result = md.convert(path)
            return result.text_content
        except Exception:
            return self._load_fallback(path)

    def _load_with_pymupdf(self, path: str, pdf_hash: str) -> Tuple[str, List[Dict[str, Any]]]:
        """使用 PyMuPDF 加载 PDF，提取文本和图片。

        采用集中式仓储管理：
        - 图片存储在: extracted_images/{pdf_hash}/images/
        - manifest.json 记录 PDF 信息和页面对应关系

        Args:
            path: PDF 文件路径。
            pdf_hash: PDF 文件的 SHA256 哈希值。

        Returns:
            tuple: (markdown文本, 图片信息列表)
        """
        import fitz

        doc = fitz.open(path)
        pdf_path = Path(path)

        # 创建存储目录
        storage_dir = self._images_root / pdf_hash
        images_dir = storage_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        # manifest 信息
        manifest = {
            "pdf_hash": pdf_hash,
            "source_path": str(pdf_path.absolute()),
            "source_filename": pdf_path.name,
            "page_count": len(doc),
            "extracted_at": datetime.now().isoformat(),
            "images": []
        }

        markdown_parts = []
        images_info = []

        for page_num in range(len(doc)):
            page = doc[page_num]

            # 页面标题
            page_md = f"\n## Page {page_num + 1}\n"

            # 提取文本
            text = page.get_text().strip()
            if text:
                page_md += f"{text}\n"

            # 提取图片
            page_images = page.get_images(full=True)
            for img_idx, img in enumerate(page_images):
                xref = img[0]
                base_image = doc.extract_image(xref)
                ext = base_image["ext"]
                img_bytes = base_image["image"]

                # 使用简单序号作为文件名（保持一致性）
                img_filename = f"img_{len(images_info)}.{ext}"
                img_path = images_dir / img_filename

                # 保存图片
                with open(img_path, "wb") as f:
                    f.write(img_bytes)

                # 添加 markdown 图片引用（使用相对路径）
                img_ref = f"![page{page_num + 1}_img{img_idx}]({img_filename})"
                page_md += f"\n{img_ref}\n"

                # 记录图片信息
                img_info = {
                    "index": len(images_info),
                    "page": page_num + 1,
                    "image_index_on_page": img_idx,
                    "filename": img_filename,
                    "path": str(img_path.absolute()),
                    "relative_path": str(img_path.relative_to(self._images_root)),
                    "width": base_image.get("width"),
                    "height": base_image.get("height"),
                    "ext": ext,
                    "md_ref": img_ref
                }
                images_info.append(img_info)
                manifest["images"].append({
                    "index": len(images_info) - 1,
                    "page": page_num + 1,
                    "filename": img_filename
                })

            markdown_parts.append(page_md)

        # 保存 manifest
        manifest_path = storage_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        doc.close()
        return "\n".join(markdown_parts), images_info

    def _load_fallback(self, path: str) -> str:
        """使用回退方法加载 PDF（基本文本提取）。"""
        try:
            import PyPDF2

            text_parts = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                metadata = {}
                if reader.metadata:
                    metadata = {
                        k: str(v) for k, v in reader.metadata.items()
                    }

                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)

            return "\n\n".join(text_parts) if text_parts else ""

        except ImportError:
            return self._load_with_basic_parser(path)

    def _load_with_basic_parser(self, path: str) -> str:
        """无外部依赖的基本 PDF 文本提取。"""
        return ""

    def _get_page_count(self, path: str) -> int:
        """获取 PDF 的页数。"""
        try:
            import fitz
            doc = fitz.open(path)
            count = len(doc)
            doc.close()
            return count
        except Exception:
            try:
                import PyPDF2
                with open(path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    return len(reader.pages)
            except Exception:
                return 0

    def _generate_document_id(
        self,
        path: str,
        text: str,
        pdf_hash: str
    ) -> str:
        """生成唯一的文档 ID。

        使用 PDF 哈希值作为文档标识的一部分，确保幂等性。
        """
        return f"doc_{pdf_hash[:16]}"

    def get_storage_info(self, pdf_path: str) -> Dict[str, Any]:
        """获取指定 PDF 的图片存储信息。

        Args:
            pdf_path: PDF 文件路径。

        Returns:
            包含存储路径和图片信息的字典。
        """
        pdf_hash = self._compute_pdf_hash(pdf_path)
        storage_dir = self._images_root / pdf_hash
        manifest_path = storage_dir / "manifest.json"

        info = {
            "pdf_hash": pdf_hash,
            "storage_dir": str(storage_dir),
            "images_dir": str(storage_dir / "images"),
            "exists": storage_dir.exists()
        }

        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                info["manifest"] = json.load(f)

        return info


class PDFLoaderFactory:
    """用于创建 PDF 加载器的工厂类。"""

    @staticmethod
    def create(
        extract_images: bool = True,
        images_output_dir: Optional[str] = None
    ) -> PDFLoader:
        """创建新的 PDF 加载器实例。

        Args:
            extract_images: 是否提取图片。
            images_output_dir: 图片存储目录。

        Returns:
            PDFLoader 实例。
        """
        return PDFLoader(
            extract_images=extract_images,
            images_output_dir=images_output_dir
        )