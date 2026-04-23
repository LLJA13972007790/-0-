"""文档摄入管道 - 将文档处理为文本块

本模块实现了主要的摄入管道，用于协调从文件完整性检查、
加载、分词、转换、编码到存储的完整流程。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict, Callable
import logging
import time

from src.core.settings import Settings, SplitterConfig
from src.ingestion.models import Document, Chunk, Record
from src.libs.splitter.base_splitter import BaseSplitter, SplitResult
from src.libs.splitter.splitter_factory import SplitterFactory
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.pdf_loader import PDFLoader
from src.libs.loader.file_integrity import FileIntegrityChecker, compute_sha256
from src.ingestion.transform.base_transform import BaseTransform
from src.ingestion.transform.chunk_refiner import ChunkRefiner
from src.ingestion.transform.metadata_enricher import MetadataEnricher
from src.ingestion.transform.image_captioner import ImageCaptioner
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder
from src.ingestion.storage.vector_upserter import VectorUpserter
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.image_storage import ImageStorage


logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """管道错误基类。"""
    pass


class IntegrityCheckError(PipelineError):
    """文件完整性检查失败时抛出。"""
    pass


class LoadError(PipelineError):
    """文档加载失败时抛出。"""
    pass


class SplitError(PipelineError):
    """文档分词失败时抛出。"""
    pass


class TransformError(PipelineError):
    """文本块转换失败时抛出。"""
    pass


class EncodeError(PipelineError):
    """编码失败时抛出。"""
    pass


class StorageError(PipelineError):
    """存储操作失败时抛出。"""
    pass


@dataclass
class PipelineStageResult:
    """管道阶段执行结果。

    属性:
        stage: 阶段名称。
        success: 阶段是否成功。
        duration_seconds: 阶段耗时（秒）。
        error: 失败时的错误信息。
        records: 阶段产生的记录（如果适用）。
    """

    stage: str
    success: bool
    duration_seconds: float = 0.0
    error: Optional[str] = None
    records: List[Any] = field(default_factory=list)


@dataclass
class PipelineConfig:
    """摄入管道的配置。

    属性:
        chunk_size: 文本块的目标大小。
        chunk_overlap: 相邻文本块之间的重叠长度。
        collection: 存储的集合名称。
        skip_existing: 是否跳过已处理的文件。
        enable_transforms: 是否启用转换阶段。
        enable_dense: 是否启用稠密编码。
        enable_sparse: 是否启用稀疏编码。
    """
    chunk_size: int = 500
    chunk_overlap: int = 50
    collection: str = "default"
    skip_existing: bool = True
    enable_transforms: bool = True
    enable_dense: bool = True
    enable_sparse: bool = True


class IngestionPipeline:
    """文档完整摄入管道。

    该管道处理以下完整流程：
    1. 文件完整性检查（SHA256）
    2. 文档加载
    3. 文本分词为块
    4. 块转换（精炼、丰富、描述生成）
    5. 稠密和稀疏编码
    6. 向量和BM25存储

    属性:
        config: 管道配置。
        settings: 可选的Settings实例。
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        settings: Optional[Settings] = None,
        loader: Optional[BaseLoader] = None,
        splitter: Optional[BaseSplitter] = None,
        transforms: Optional[List[BaseTransform]] = None,
        dense_encoder: Optional[DenseEncoder] = None,
        sparse_encoder: Optional[SparseEncoder] = None,
    ):
        """初始化摄入管道。

        参数:
            config: 可选的PipelineConfig。
            settings: 可选的Settings，用于配置组件。
            loader: 可选的自定义加载器。
            splitter: 可选的自定义分词器。
            transforms: 可选的转换器列表。
            dense_encoder: 可选的稠密编码器。
            sparse_encoder: 可选的稀疏编码器。
        """
        self.config = config or PipelineConfig()
        self.settings = settings
        self._loader = loader
        self._splitter = splitter
        self._transforms = transforms or []
        self._dense_encoder = dense_encoder
        self._sparse_encoder = sparse_encoder

        # 存储组件
        self._vector_upserter = VectorUpserter(collection=self.config.collection)
        self._bm25_indexer = BM25Indexer()
        self._image_storage = ImageStorage()
        self._integrity_checker = FileIntegrityChecker()

    @property
    def loader(self) -> BaseLoader:
        """获取文档加载器。"""
        if self._loader is None:
            self._loader = PDFLoader()
        return self._loader

    @property
    def splitter(self) -> BaseSplitter:
        """获取文本分词器。"""
        if self._splitter is None:
            splitter_config = SplitterConfig(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            self._splitter = SplitterFactory.create_with_config(splitter_config)
        return self._splitter

    def run(self, file_path: str) -> List[Record]:
        """在文件上运行完整的摄入管道。

        参数:
            file_path: 文档文件的路径。

        返回:
            每个文本块对应的Record对象列表。

        抛出:
            IntegrityCheckError: 文件完整性检查失败或应跳过。
            LoadError: 文档加载失败。
            SplitError: 文档分词失败。
            TransformError: 转换失败。
            EncodeError: 编码失败。
            StorageError: 存储操作失败。
        """
        results = []
        start_time = time.time()

        try:
            # 阶段1：完整性检查
            file_hash = self._check_integrity(file_path)

            # 阶段2：加载文档
            doc = self._load_document(file_path)

            # 阶段3：分词文档
            chunks = self._split_document(doc)

            # 阶段4：转换文本块
            if self.config.enable_transforms:
                chunks = self._transform_chunks(chunks)

            # 阶段5：编码文本块
            dense_results = None
            sparse_results = None

            if self.config.enable_dense and self._dense_encoder:
                dense_results = self._encode_dense(chunks)

            if self.config.enable_sparse and self._sparse_encoder:
                sparse_results = self._encode_sparse(chunks)

            # 阶段6：存储
            records = self._store(chunks, dense_results, sparse_results)
            results = records

            # 标记文件为成功处理
            self._integrity_checker.mark_success(file_hash)

            logger.info(f"管道完成：从 {file_path} 处理得到 {len(results)} 条记录")

        except Exception as e:
            logger.error(f"管道失败：{e}")
            raise

        return results

    def _check_integrity(self, file_path: str) -> str:
        """阶段1：检查文件完整性。

        参数:
            file_path: 文件路径。

        返回:
            文件哈希值。

        抛出:
            IntegrityCheckError: 如果文件应被跳过或检查失败。
        """
        stage_start = time.time()

        try:
            file_hash = compute_sha256(file_path)

            if self.config.skip_existing and self._integrity_checker.should_skip(file_hash):
                logger.info(f"跳过 {file_path} - 已处理过")
                raise IntegrityCheckError(f"文件已处理：{file_path}")

            duration = time.time() - stage_start
            logger.debug(f"完整性检查完成，耗时 {duration:.2f}秒")

            return file_hash

        except IntegrityCheckError:
            raise
        except Exception as e:
            raise IntegrityCheckError(f"完整性检查失败：{e}") from e

    def _load_document(self, file_path: str) -> Document:
        """阶段2：加载文档。

        参数:
            file_path: 文件路径。

        返回:
            已加载的Document。

        抛出:
            LoadError: 如果加载失败。
        """
        stage_start = time.time()

        try:
            doc = self.loader.load(file_path)
            duration = time.time() - stage_start
            logger.debug(f"加载完成，耗时 {duration:.2f}秒：{doc.id}")
            return doc

        except FileNotFoundError as e:
            raise LoadError(f"文件未找到：{file_path}") from e
        except Exception as e:
            raise LoadError(f"加载失败：{e}") from e

    def _split_document(self, document: Document) -> List[Chunk]:
        """阶段3：将文档分词为块。

        参数:
            document: 要分词的文档。

        返回:
            Chunk列表。

        抛出:
            SplitError: 如果分词失败。
        """
        stage_start = time.time()

        try:
            split_result = self.splitter.split_document(document)
            chunks = split_result.chunks
            duration = time.time() - stage_start
            logger.debug(f"分词完成，耗时 {duration:.2f}秒：{len(chunks)} 个块")
            return chunks

        except Exception as e:
            raise SplitError(f"分词失败：{e}") from e

    def _create_chunks_from_split(
        self,
        document: Document,
        split_result: SplitResult
    ) -> List[Chunk]:
        """从分词结果创建Chunk对象。

        参数:
            document: 源文档。
            split_result: 分词器返回的结果。

        返回:
            Chunk对象列表。
        """
        chunks = []
        offset = 0

        for i, text_chunk in enumerate(split_result.chunks):
            chunk_id = self._generate_chunk_id(document, i, text_chunk)
            chunk = Chunk(
                id=chunk_id,
                text=text_chunk,
                metadata={
                    **document.metadata.copy(),
                    "document_id": document.id,
                    "chunk_index": i,
                    "splitter": split_result.metadata.get("splitter", "unknown") if split_result.metadata else "unknown",
                },
                start_offset=offset,
                end_offset=offset + len(text_chunk)
            )
            chunks.append(chunk)
            offset += len(text_chunk)

        return chunks

    def _transform_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """阶段4：转换文本块。

        参数:
            chunks: 要转换的块。

        返回:
            转换后的块。

        抛出:
            TransformError: 如果转换失败。
        """
        stage_start = time.time()
        transformed = chunks

        try:
            for transform in self._transforms:
                if transform.enabled:
                    transformed = transform.transform_batch(transformed)

            duration = time.time() - stage_start
            logger.debug(f"转换完成，耗时 {duration:.2f}秒")

            return transformed

        except Exception as e:
            raise TransformError(f"转换失败：{e}") from e

    def _encode_dense(self, chunks: List[Chunk]) -> List:
        """阶段5a：稠密编码。

        参数:
            chunks: 要编码的块。

        返回:
            稠密编码结果。

        抛出:
            EncodeError: 如果编码失败。
        """
        stage_start = time.time()

        try:
            if self._dense_encoder:
                result = self._dense_encoder.encode_batch(chunks)
                duration = time.time() - stage_start
                logger.debug(f"稠密编码完成，耗时 {duration:.2f}秒")
                return result.results if hasattr(result, 'results') else result
            return []

        except Exception as e:
            raise EncodeError(f"稠密编码失败：{e}") from e

    def _encode_sparse(self, chunks: List[Chunk]) -> List:
        """阶段5b：稀疏编码。

        参数:
            chunks: 要编码的块。

        返回:
            稀疏编码结果。

        抛出:
            EncodeError: 如果编码失败。
        """
        stage_start = time.time()

        try:
            if self._sparse_encoder:
                results = self._sparse_encoder.encode_batch(chunks)
                duration = time.time() - stage_start
                logger.debug(f"稀疏编码完成，耗时 {duration:.2f}秒")
                return results
            return []

        except Exception as e:
            raise EncodeError(f"稀疏编码失败：{e}") from e

    def _store(
        self,
        chunks: List[Chunk],
        dense_results: Optional[List],
        sparse_results: Optional[List]
    ) -> List[Record]:
        """阶段6：存储文本块和向量。

        参数:
            chunks: 要存储的块。
            dense_results: 稠密编码结果。
            sparse_results: 稀疏编码结果。

        返回:
            Record对象列表。

        抛出:
            StorageError: 如果存储失败。
        """
        stage_start = time.time()
        records = []

        try:
            # 构建BM25索引的词项权重
            term_weights_list = []
            if sparse_results:
                for result in sparse_results:
                    if hasattr(result, 'term_weights'):
                        term_weights_list.append(result.term_weights)
                    elif isinstance(result, dict):
                        term_weights_list.append(result.get('term_weights', {}))
                    else:
                        term_weights_list.append({})
            else:
                term_weights_list = [{} for _ in chunks]

            # 写入向量存储
            chunk_ids = [c.id for c in chunks]
            for i, chunk in enumerate(chunks):
                dense_vec = None
                sparse_vec = None

                if dense_results and i < len(dense_results):
                    result = dense_results[i]
                    dense_vec = result.vector if hasattr(result, 'vector') else result.get('vector')

                if sparse_results and i < len(sparse_results):
                    result = sparse_results[i]
                    sparse_vec = result.term_weights if hasattr(result, 'term_weights') else result.get('term_weights', {})

                record = Record(
                    chunk_id=chunk.id,
                    collection=self.config.collection,
                    dense_vector=dense_vec,
                    sparse_vector=sparse_vec,
                    metadata=chunk.metadata
                )

                self._vector_upserter.upsert(
                    chunk_id=record.chunk_id,
                    text=chunk.text,
                    dense_vector=record.dense_vector,
                    sparse_vector=record.sparse_vector,
                    metadata=record.metadata
                )

                records.append(record)

            # 构建BM25索引
            if self.config.enable_sparse and term_weights_list:
                self._bm25_indexer.build(chunk_ids, term_weights_list)
                self._bm25_indexer.save(self.config.collection)

            duration = time.time() - stage_start
            logger.debug(f"存储完成，耗时 {duration:.2f}秒：{len(records)} 条记录")

            return records

        except Exception as e:
            raise StorageError(f"存储失败：{e}") from e

    def _generate_chunk_id(self, document: Document, index: int, text: str) -> str:
        """生成唯一的块ID。

        参数:
            document: 源文档。
            index: 块索引。
            text: 块文本。

        返回:
            唯一的块ID。
        """
        import hashlib
        content = f"{document.id}:{index}:{len(text)}"
        hash_part = hashlib.sha256(content.encode()).hexdigest()[:16]
        return f"chunk_{hash_part}"

    def add_transform(self, transform: BaseTransform) -> None:
        """向管道添加转换器。

        参数:
            transform: 要添加的转换器。
        """
        self._transforms.append(transform)

    def set_dense_encoder(self, encoder: DenseEncoder) -> None:
        """设置稠密编码器。

        参数:
            encoder: 要使用的稠密编码器。
        """
        self._dense_encoder = encoder

    def set_sparse_encoder(self, encoder: SparseEncoder) -> None:
        """设置稀疏编码器。

        参数:
            encoder: 要使用的稀疏编码器。
        """
        self._sparse_encoder = encoder


def create_pipeline(
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    collection: str = "default",
    settings: Optional[Settings] = None
) -> IngestionPipeline:
    """使用指定配置创建摄入管道。

    参数:
        chunk_size: 目标块大小。
        chunk_overlap: 块重叠长度。
        collection: 集合名称。
        settings: 可选的Settings实例。

    返回:
        配置好的IngestionPipeline实例。
    """
    config = PipelineConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        collection=collection
    )
    return IngestionPipeline(config=config, settings=settings)