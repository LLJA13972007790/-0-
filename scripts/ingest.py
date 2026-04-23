#!/usr/bin/env python3
"""用于将文档摄入到知识库的摄入脚本。

此脚本提供摄入管道的命令行界面，
支持基于文件完整性（SHA256）的增量处理。

用法:
    python scripts/ingest.py --collection <name> --path <file_or_dir>
    python scripts/ingest.py --collection <name> --path <file_or_dir> --force
    python scripts/ingest.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

# 将 src 添加到导入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.pipeline import (
    IngestionPipeline,
    PipelineConfig,
    IntegrityCheckError,
    LoadError,
    SplitError,
    TransformError,
    EncodeError,
    StorageError,
)
from src.core.settings import load_settings


# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def find_files_to_process(
    path: str,
    extensions: Optional[List[str]] = None
) -> List[str]:
    """在路径中找到所有可处理的文件。

    Args:
        path: 文件或目录路径。
        extensions: 要处理的文件扩展名列表（例如 [".pdf", ".txt"]）。

    Returns:
        要处理的文件路径列表。
    """
    if extensions is None:
        extensions = [".pdf", ".txt", ".md"]

    path_obj = Path(path)

    if path_obj.is_file():
        return [str(path_obj)]
    elif path_obj.is_dir():
        files = []
        for ext in extensions:
            files.extend([str(f) for f in path_obj.rglob(f"*{ext}")])
        return sorted(files)
    else:
        logger.error(f"路径未找到: {path}")
        return []


def run_ingestion(
    collection: str,
    path: str,
    force: bool = False,
    settings_path: Optional[str] = None
) -> int:
    """运行摄入管道。

    Args:
        collection: 集合名称。
        path: 要处理的文件或目录路径。
        force: 即使文件未更改也强制重新处理。
        settings_path: 可选的设置文件路径。

    Returns:
        成功处理的文件数量。
    """
    # 如果提供了设置则加载设置
    settings = None
    if settings_path and os.path.exists(settings_path):
        try:
            settings = load_settings(settings_path)
            logger.info(f"从 {settings_path} 加载了设置")
        except Exception as e:
            logger.warning(f"加载设置失败: {e}")

    # 找到要处理的文件
    files = find_files_to_process(path)
    if not files:
        logger.warning(f"在: {path} 中未找到要处理的文件")
        return 0

    logger.info(f"找到 {len(files)} 个文件要处理")

    # 创建管道配置
    config = PipelineConfig(
        collection=collection,
        skip_existing=not force,
        enable_transforms=True,
        enable_dense=True,
        enable_sparse=True
    )

    # 创建管道
    pipeline = IngestionPipeline(config=config, settings=settings)

    # 添加默认转换
    from src.ingestion.transform.chunk_refiner import ChunkRefiner
    from src.ingestion.transform.metadata_enricher import MetadataEnricher

    pipeline.add_transform(ChunkRefiner())
    pipeline.add_transform(MetadataEnricher())

    # 处理文件
    successful = 0
    failed = 0

    for file_path in files:
        try:
            logger.info(f"正在处理: {file_path}")
            records = pipeline.run(file_path)
            logger.info(f"成功处理了 {len(records)} 条记录 from {file_path}")
            successful += 1

        except IntegrityCheckError as e:
            if "already processed" in str(e):
                logger.info(f"跳过（未更改）: {file_path}")
            else:
                logger.error(f"完整性检查失败 for {file_path}: {e}")
                failed += 1

        except (LoadError, SplitError, TransformError, EncodeError, StorageError) as e:
            logger.error(f"处理失败 {file_path}: {e}")
            failed += 1

        except Exception as e:
            logger.error(f"处理 {file_path} 时出现意外错误: {e}")
            failed += 1

    # 摘要
    logger.info(f"摄入完成: {successful} 成功, {failed} 失败")

    return successful


def main() -> int:
    """摄入脚本的主入口点。

    Returns:
        退出代码（0 成功，1 失败）。
    """
    parser = argparse.ArgumentParser(
        description="将文档摄入到知识库",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 处理单个 PDF 文件
    python scripts/ingest.py --collection mydocs --path ./document.pdf

    # 处理目录中的所有文件
    python scripts/ingest.py --collection mydocs --path ./documents/

    # 强制重新处理所有文件
    python scripts/ingest.py --collection mydocs --path ./documents/ --force

    # 使用自定义设置
    python scripts/ingest.py --collection mydocs --path ./doc.pdf --settings ./config/settings.yaml
        """
    )

    parser.add_argument(
        "--collection",
        required=True,
        help="摄入文档的集合名称"
    )

    parser.add_argument(
        "--path",
        required=True,
        help="要摄入的文件或目录路径"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新处理所有文件（跳过完整性检查）"
    )

    parser.add_argument(
        "--settings",
        help="settings.yaml 文件的路径"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="启用详细日志记录"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        run_ingestion(
            collection=args.collection,
            path=args.path,
            force=args.force,
            settings_path=args.settings
        )
        return 0

    except KeyboardInterrupt:
        logger.info("摄入被用户中断")
        return 1

    except Exception as e:
        logger.error(f"摄入失败: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())