"""
Main ingestion script for processing documents into MongoDB vector database.
"""

import os
import asyncio
import logging
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import argparse
from dataclasses import dataclass

import certifi
from pymongo import AsyncMongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from dotenv import load_dotenv

from ingestion.chunker import ChunkingConfig, create_chunker, DocumentChunk
from ingestion.embedder import create_embedder
from settings import load_settings

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class IngestionConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_chunk_size: int = 2000
    max_tokens: int = 512


@dataclass
class IngestionResult:
    document_id: str
    title: str
    chunks_created: int
    processing_time_ms: float
    errors: List[str]


class DocumentIngestionPipeline:

    def __init__(
        self,
        config: IngestionConfig,
        documents_folder: str = "documents",
        clean_before_ingest: bool = False
    ):
        self.config = config
        self.documents_folder = documents_folder
        self.clean_before_ingest = clean_before_ingest
        self.settings = load_settings()
        self.mongo_client: Optional[AsyncMongoClient] = None
        self.db: Optional[Any] = None

        self.chunker_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            max_chunk_size=config.max_chunk_size,
            max_tokens=config.max_tokens
        )

        self.chunker = create_chunker(self.chunker_config)
        self.embedder = create_embedder()
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return

        logger.info("Initializing ingestion pipeline...")

        try:
            self.mongo_client = AsyncMongoClient(
                self.settings.mongodb_uri,
                serverSelectionTimeoutMS=5000,
                tlsCAFile=certifi.where()
            )
            self.db = self.mongo_client[self.settings.mongodb_database]
            await self.mongo_client.admin.command("ping")
            logger.info(f"Connected to MongoDB database: {self.settings.mongodb_database}")

        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.exception("mongodb_connection_failed", error=str(e))
            raise

        self._initialized = True
        logger.info("Ingestion pipeline initialized")

    async def close(self) -> None:
        if self._initialized and self.mongo_client:
            await self.mongo_client.close()
            self.mongo_client = None
            self.db = None
            self._initialized = False
            logger.info("MongoDB connection closed")

    def _find_document_files(self) -> List[str]:
        if not os.path.exists(self.documents_folder):
            logger.error(f"Documents folder not found: {self.documents_folder}")
            return []

        patterns = [
            "*.md", "*.markdown", "*.txt",
            "*.pdf",
            "*.docx", "*.doc",
            "*.pptx", "*.ppt",
            "*.xlsx", "*.xls",
            "*.html", "*.htm",
            "*.mp3", "*.wav", "*.m4a", "*.flac",
            "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff",
        ]
        files = []

        for pattern in patterns:
            files.extend(
                glob.glob(
                    os.path.join(self.documents_folder, "**", pattern),
                    recursive=True
                )
            )

        return sorted(files)

    def _read_pdf_pymupdf(self, file_path: str) -> Optional[str]:
        """
        Lê PDF com texto nativo usando pymupdf.
        Muito mais preciso para PDFs com texto real (não escaneados).
        Retorna None se o PDF for uma imagem pura (sem texto extraível).
        """
        try:
            import fitz  # pymupdf

            doc = fitz.open(file_path)
            texto_total = []

            for page_num, page in enumerate(doc):
                texto = page.get_text("text")
                if texto.strip():
                    texto_total.append(f"## Página {page_num + 1}\n\n{texto}")

            doc.close()

            conteudo = "\n\n".join(texto_total)

            # Se extraiu menos de 50 chars, provavelmente é PDF de imagem
            if len(conteudo.strip()) < 50:
                return None

            return conteudo

        except Exception as e:
            logger.error(f"pymupdf failed for {file_path}: {e}")
            return None

    def _read_pdf_ocr(self, file_path: str) -> tuple[str, Optional[Any]]:
        """
        Lê PDF de imagem usando EasyOCR via Docling.
        Usado apenas como fallback quando pymupdf não extrai texto.
        """
        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
            from docling.datamodel.base_models import InputFormat

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True
            pipeline_options.ocr_options = EasyOcrOptions(
                lang=['pt', 'en'],
                force_full_page_ocr=True
            )
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=pipeline_options
                    )
                }
            )

            result = converter.convert(file_path)
            markdown_content = result.document.export_to_markdown()
            logger.info(f"Successfully converted {os.path.basename(file_path)} with EasyOCR")
            return (markdown_content, result.document)

        except Exception as e:
            logger.error(f"EasyOCR failed for {file_path}: {e}")
            return (f"[Error: Could not read PDF {os.path.basename(file_path)}]", None)

    def _read_document(self, file_path: str) -> tuple[str, Optional[Any]]:
        file_ext = os.path.splitext(file_path)[1].lower()

        # ── Áudio ──────────────────────────────────────────────────
        audio_formats = ['.mp3', '.wav', '.m4a', '.flac']
        if file_ext in audio_formats:
            return self._transcribe_audio(file_path)

        # ── Imagens ────────────────────────────────────────────────
        image_formats = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        if file_ext in image_formats:
            return self._read_image_ocr(file_path)

        # ── PDF ────────────────────────────────────────────────────
        if file_ext == '.pdf':
            try:
                # Tenta pymupdf primeiro (mais preciso para texto nativo)
                resultado = self._read_pdf_pymupdf(file_path)
                if resultado:
                    logger.info(f"Successfully read {os.path.basename(file_path)} with pymupdf")
                    return (resultado, None)

                # Fallback: EasyOCR via Docling (para PDFs de imagem pura)
                logger.info(f"PDF parece ser imagem, usando EasyOCR: {os.path.basename(file_path)}")
                return self._read_pdf_ocr(file_path)

            except Exception as e:
                logger.error(f"Failed to read PDF {file_path}: {e}")
                return (f"[Error: Could not read PDF {os.path.basename(file_path)}]", None)

        # ── Docling (DOCX, PPTX, XLSX, HTML, MD) ──────────────────
        docling_formats = [
            '.docx', '.doc', '.pptx', '.ppt',
            '.xlsx', '.xls', '.html', '.htm',
            '.md', '.markdown'
        ]

        if file_ext in docling_formats:
            try:
                from docling.document_converter import DocumentConverter
                logger.info(f"Converting {file_ext} file using Docling: {os.path.basename(file_path)}")
                converter = DocumentConverter()
                result = converter.convert(file_path)
                markdown_content = result.document.export_to_markdown()
                logger.info(f"Successfully converted {os.path.basename(file_path)} to markdown")
                return (markdown_content, result.document)

            except Exception as e:
                logger.error(f"Failed to convert {file_path} with Docling: {e}")
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        return (f.read(), None)
                except Exception:
                    return (f"[Error: Could not read file {os.path.basename(file_path)}]", None)

        # ── Texto simples ──────────────────────────────────────────
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return (f.read(), None)
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return (f.read(), None)

    def _read_image_ocr(self, file_path: str) -> tuple[str, Optional[Any]]:
        """Lê imagem usando EasyOCR via Docling."""
        try:
            from docling.document_converter import DocumentConverter, ImageFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
            from docling.datamodel.base_models import InputFormat

            logger.info(f"Processing image with EasyOCR: {os.path.basename(file_path)}")

            image_pipeline_options = PdfPipelineOptions()
            image_pipeline_options.do_ocr = True
            image_pipeline_options.ocr_options = EasyOcrOptions(
                lang=['pt', 'en'],
                force_full_page_ocr=True
            )
            converter = DocumentConverter(
                format_options={
                    InputFormat.IMAGE: ImageFormatOption(
                        pipeline_options=image_pipeline_options
                    )
                }
            )

            result = converter.convert(file_path)
            markdown_content = result.document.export_to_markdown()
            logger.info(f"Successfully processed image {os.path.basename(file_path)}")
            return (markdown_content, result.document)

        except Exception as e:
            logger.error(f"Image OCR failed for {file_path}: {e}")
            return (f"[Error: Could not process image {os.path.basename(file_path)}]", None)

    def _transcribe_audio(self, file_path: str) -> tuple[str, Optional[Any]]:
        try:
            from docling.document_converter import DocumentConverter, AudioFormatOption
            from docling.datamodel.pipeline_options import AsrPipelineOptions
            from docling.datamodel import asr_model_specs
            from docling.datamodel.base_models import InputFormat
            from docling.pipeline.asr_pipeline import AsrPipeline

            audio_path = Path(file_path).resolve()
            logger.info(f"Transcribing audio file using Whisper Turbo: {audio_path.name}")

            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            pipeline_options = AsrPipelineOptions()
            pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

            converter = DocumentConverter(
                format_options={
                    InputFormat.AUDIO: AudioFormatOption(
                        pipeline_cls=AsrPipeline,
                        pipeline_options=pipeline_options,
                    )
                }
            )

            result = converter.convert(audio_path)
            markdown_content = result.document.export_to_markdown()
            logger.info(f"Successfully transcribed {os.path.basename(file_path)}")
            return (markdown_content, result.document)

        except Exception as e:
            logger.error(f"Failed to transcribe {file_path} with Whisper ASR: {e}")
            return (f"[Error: Could not transcribe audio file {os.path.basename(file_path)}]", None)

    def _extract_title(self, content: str, file_path: str) -> str:
        lines = content.split('\n')
        for line in lines[:10]:
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()
        return os.path.splitext(os.path.basename(file_path))[0]

    def _extract_document_metadata(self, content: str, file_path: str) -> Dict[str, Any]:
        metadata = {
            "file_path": file_path,
            "source": file_path,
            "file_size": len(content),
            "ingestion_date": datetime.now().isoformat()
        }

        if content.startswith('---'):
            try:
                import yaml
                end_marker = content.find('\n---\n', 4)
                if end_marker != -1:
                    frontmatter = content[4:end_marker]
                    yaml_metadata = yaml.safe_load(frontmatter)
                    if isinstance(yaml_metadata, dict):
                        metadata.update(yaml_metadata)
            except ImportError:
                logger.warning("PyYAML not installed, skipping frontmatter extraction")
            except Exception as e:
                logger.warning(f"Failed to parse frontmatter: {e}")

        lines = content.split('\n')
        metadata['line_count'] = len(lines)
        metadata['word_count'] = len(content.split())

        return metadata

    async def _save_to_mongodb(
        self,
        title: str,
        source: str,
        content: str,
        chunks: List[DocumentChunk],
        metadata: Dict[str, Any]
    ) -> str:
        documents_collection = self.db[self.settings.mongodb_collection_documents]
        chunks_collection = self.db[self.settings.mongodb_collection_chunks]

        document_dict = {
            "title": title,
            "source": source,
            "content": content,
            "metadata": metadata,
            "created_at": datetime.now()
        }

        document_result = await documents_collection.insert_one(document_dict)
        document_id = document_result.inserted_id
        logger.info(f"Inserted document with ID: {document_id}")

        chunk_dicts = []
        for chunk in chunks:
            chunk_dict = {
                "document_id": document_id,
                "content": chunk.content,
                "embedding": chunk.embedding,
                "chunk_index": chunk.index,
                "metadata": chunk.metadata,
                "token_count": chunk.token_count,
                "created_at": datetime.now()
            }
            chunk_dicts.append(chunk_dict)

        if chunk_dicts:
            await chunks_collection.insert_many(chunk_dicts, ordered=False)
            logger.info(f"Inserted {len(chunk_dicts)} chunks")

        return str(document_id)

    async def _clean_databases(self) -> None:
        logger.warning("Cleaning existing data from MongoDB...")

        documents_collection = self.db[self.settings.mongodb_collection_documents]
        chunks_collection = self.db[self.settings.mongodb_collection_chunks]

        chunks_result = await chunks_collection.delete_many({})
        logger.info(f"Deleted {chunks_result.deleted_count} chunks")

        docs_result = await documents_collection.delete_many({})
        logger.info(f"Deleted {docs_result.deleted_count} documents")

    async def _ingest_single_document(self, file_path: str) -> IngestionResult:
        start_time = datetime.now()

        document_content, docling_doc = self._read_document(file_path)
        document_title = self._extract_title(document_content, file_path)
        document_source = os.path.relpath(file_path, self.documents_folder)
        document_metadata = self._extract_document_metadata(document_content, file_path)

        logger.info(f"Processing document: {document_title}")

        chunks = await self.chunker.chunk_document(
            content=document_content,
            title=document_title,
            source=document_source,
            metadata=document_metadata,
            docling_doc=docling_doc
        )

        if not chunks:
            logger.warning(f"No chunks created for {document_title}")
            return IngestionResult(
                document_id="",
                title=document_title,
                chunks_created=0,
                processing_time_ms=(datetime.now() - start_time).total_seconds() * 1000,
                errors=["No chunks created"]
            )

        logger.info(f"Created {len(chunks)} chunks")

        embedded_chunks = await self.embedder.embed_chunks(chunks)
        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")

        document_id = await self._save_to_mongodb(
            document_title,
            document_source,
            document_content,
            embedded_chunks,
            document_metadata
        )

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return IngestionResult(
            document_id=document_id,
            title=document_title,
            chunks_created=len(chunks),
            processing_time_ms=processing_time,
            errors=[]
        )

    async def ingest_documents(
        self,
        progress_callback: Optional[callable] = None
    ) -> List[IngestionResult]:
        if not self._initialized:
            await self.initialize()

        if self.clean_before_ingest:
            await self._clean_databases()

        document_files = self._find_document_files()

        if not document_files:
            logger.warning(f"No supported document files found in {self.documents_folder}")
            return []

        logger.info(f"Found {len(document_files)} document files to process")

        results = []

        for i, file_path in enumerate(document_files):
            try:
                logger.info(f"Processing file {i+1}/{len(document_files)}: {file_path}")
                result = await self._ingest_single_document(file_path)
                results.append(result)

                if progress_callback:
                    progress_callback(i + 1, len(document_files))

            except Exception as e:
                logger.exception(f"Failed to process {file_path}: {e}")
                results.append(IngestionResult(
                    document_id="",
                    title=os.path.basename(file_path),
                    chunks_created=0,
                    processing_time_ms=0,
                    errors=[str(e)]
                ))

        total_chunks = sum(r.chunks_created for r in results)
        total_errors = sum(len(r.errors) for r in results)

        logger.info(
            f"Ingestion complete: {len(results)} documents, "
            f"{total_chunks} chunks, {total_errors} errors"
        )

        return results


async def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into MongoDB vector database")
    parser.add_argument("--documents", "-d", default="documents", help="Documents folder path")
    parser.add_argument("--clean", action="store_true", help="Clean existing data before ingestion")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    config = IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_chunk_size=args.chunk_size * 2,
        max_tokens=args.max_tokens
    )

    pipeline = DocumentIngestionPipeline(
        config=config,
        documents_folder=args.documents,
        clean_before_ingest=args.clean
    )

    def progress_callback(current: int, total: int) -> None:
        print(f"Progress: {current}/{total} documents processed")

    try:
        start_time = datetime.now()
        results = await pipeline.ingest_documents(progress_callback)
        total_time = (datetime.now() - start_time).total_seconds()

        print("\n" + "=" * 50)
        print("INGESTION SUMMARY")
        print("=" * 50)
        print(f"Documents processed: {len(results)}")
        print(f"Total chunks created: {sum(r.chunks_created for r in results)}")
        print(f"Total errors: {sum(len(r.errors) for r in results)}")
        print(f"Total processing time: {total_time:.2f} seconds")
        print()

        for result in results:
            status = "[OK]" if not result.errors else "[FAILED]"
            print(f"{status} {result.title}: {result.chunks_created} chunks")
            if result.errors:
                for error in result.errors:
                    print(f"  Error: {error}")

    except KeyboardInterrupt:
        print("\nIngestion interrupted by user")
    except Exception as e:
        logger.exception(f"Ingestion failed: {e}")
        raise
    finally:
        await pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())