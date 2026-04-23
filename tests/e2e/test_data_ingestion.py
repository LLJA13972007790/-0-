"""数据摄入端到端测试。"""

import pytest
import tempfile
import os
import sys
from pathlib import Path
from unittest.mock import patch, Mock

# 添加脚本到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


class TestIngestScript:
    """摄入脚本测试。"""

    def test_ingest_script_imports(self):
        """测试摄入脚本可以被导入。"""
        from scripts import ingest
        assert hasattr(ingest, "run_ingestion")
        assert hasattr(ingest, "find_files_to_process")

    def test_find_files_single_file(self, tmp_path):
        """测试查找单个文件。"""
        from scripts.ingest import find_files_to_process

        # 创建一个测试文件
        test_file = tmp_path / "test.pdf"
        test_file.write_text("fake pdf content")

        files = find_files_to_process(str(test_file))

        assert len(files) == 1
        assert files[0] == str(test_file)

    def test_find_files_directory(self, tmp_path):
        """测试在目录中查找文件。"""
        from scripts.ingest import find_files_to_process

        # 创建测试文件
        (tmp_path / "doc1.pdf").write_text("content1")
        (tmp_path / "doc2.txt").write_text("content2")
        (tmp_path / "doc3.md").write_text("content3")
        (tmp_path / "ignored.doc").write_text("ignored")

        files = find_files_to_process(str(tmp_path))

        assert len(files) == 3
        assert any("doc1.pdf" in f for f in files)
        assert any("doc2.txt" in f for f in files)
        assert any("doc3.md" in f for f in files)

    def test_find_files_no_extensions(self, tmp_path):
        """测试不匹配的扩展名被排除。"""
        from scripts.ingest import find_files_to_process

        # 只创建不匹配的文件
        (tmp_path / "doc.exe").write_text("content")
        (tmp_path / "doc.dll").write_text("content")

        files = find_files_to_process(str(tmp_path))

        assert len(files) == 0

    def test_find_files_empty_directory(self, tmp_path):
        """测试在空目录中查找文件。"""
        from scripts.ingest import find_files_to_process

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        files = find_files_to_process(str(empty_dir))

        assert len(files) == 0


class TestIngestCommandLine:
    """命令行参数解析测试。"""

    def test_parse_collection(self):
        """测试collection参数被解析。"""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--collection", required=True)
        parser.add_argument("--path", required=True)

        args = parser.parse_args(["--collection", "mycoll", "--path", "/tmp"])

        assert args.collection == "mycoll"
        assert args.path == "/tmp"

    def test_parse_force_flag(self):
        """测试force标志被解析。"""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--collection", required=True)
        parser.add_argument("--path", required=True)
        parser.add_argument("--force", action="store_true")

        args = parser.parse_args([
            "--collection", "mycoll",
            "--path", "/tmp",
            "--force"
        ])

        assert args.force is True

    def test_parse_multiple_flags(self):
        """测试解析多个可选标志。"""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--collection", required=True)
        parser.add_argument("--path", required=True)
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--settings")

        args = parser.parse_args([
            "--collection", "coll",
            "--path", "/data",
            "--force",
            "--settings", "/config.yaml"
        ])

        assert args.collection == "coll"
        assert args.force is True
        assert args.settings == "/config.yaml"


class TestIngestHelp:
    """脚本帮助和文档测试。"""

    def test_script_has_main(self):
        """测试脚本有main函数。"""
        from scripts import ingest
        assert hasattr(ingest, "main")
        assert callable(ingest.main)

    def test_script_has_find_files(self):
        """测试脚本有find_files_to_process函数。"""
        from scripts import ingest
        assert hasattr(ingest, "find_files_to_process")
        assert callable(ingest.find_files_to_process)


class TestIngestScriptEdgeCases:
    """摄入脚本边缘情况测试。"""

    def test_find_files_with_different_extensions(self, tmp_path):
        """测试查找各种扩展名的文件。"""
        from scripts.ingest import find_files_to_process

        # 创建各种扩展名的文件
        (tmp_path / "file.pdf").write_text("pdf")
        (tmp_path / "file.txt").write_text("txt")
        (tmp_path / "file.md").write_text("md")
        (tmp_path / "file.py").write_text("py")
        (tmp_path / "file.cpp").write_text("cpp")

        files = find_files_to_process(str(tmp_path))

        # 只有pdf、txt、md应被找到（默认扩展名）
        assert len(files) == 3
        assert any("file.pdf" in f for f in files)
        assert any("file.txt" in f for f in files)
        assert any("file.md" in f for f in files)

    def test_nested_directory_files(self, tmp_path):
        """测试在嵌套目录中查找文件。"""
        from scripts.ingest import find_files_to_process

        # 创建嵌套结构
        sub_dir = tmp_path / "subdir"
        sub_dir.mkdir()
        (tmp_path / "root.pdf").write_text("root")
        (sub_dir / "nested.pdf").write_text("nested")

        files = find_files_to_process(str(tmp_path))

        assert len(files) == 2
        assert any("root.pdf" in f for f in files)
        assert any("nested.pdf" in f for f in files)