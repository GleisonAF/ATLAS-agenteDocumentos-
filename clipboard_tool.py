"""
Tool que captura e processa o conteúdo do clipboard para o agente.
Suporta texto, imagens (OCR) e arquivos (PDF, DOCX, etc via Docling).
O conteúdo lido fica disponível durante toda a conversa via callback.
"""

import logging
from pathlib import Path
from typing import Annotated, Callable, Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Callback registrado pelo worflow.py para persistir conteúdo na sessão
_on_content_read: Optional[Callable] = None


def set_content_callback(callback: Callable):
    """Define callback chamado quando conteúdo é lido com sucesso."""
    global _on_content_read
    _on_content_read = callback


# =================================================================================================================
#                      FUNÇÕES INTERNAS
# =================================================================================================================

def _ocr_imagem(imagem) -> str:
    """Extrai texto de imagem usando EasyOCR."""
    try:
        import numpy as np
        import easyocr
        reader = easyocr.Reader(['pt', 'en'], gpu=False)
        img_array = np.array(imagem)
        results = reader.readtext(img_array, detail=0)
        return "\n".join(results)
    except Exception as e:
        logger.error(f"Erro no OCR da imagem: {e}")
        return ""


def _processar_arquivo_docling(caminho: str) -> str:
    """Processa qualquer arquivo suportado pelo Docling."""
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption, ImageFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions, PipelineOptions
        from docling.datamodel.base_models import InputFormat

        ext = Path(caminho).suffix.lower()

        if ext == '.pdf':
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

        elif ext in {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}:
            from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
            from docling.document_converter import ImageFormatOption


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

        else:
            converter = DocumentConverter()

        result = converter.convert(caminho)
        return result.document.export_to_markdown()

    except Exception as e:
        logger.error(f"Erro ao processar arquivo com Docling: {e}")
        return ""

def _capturar_clipboard() -> dict:
    """Captura o conteúdo atual do clipboard do sistema."""
    resultado = {"type": "empty", "content": "", "files": [], "image": None}

    # ── Tenta imagem ou arquivos ───────────────────────────────────
    try:
        from PIL import ImageGrab
        dados = ImageGrab.grabclipboard()

        if dados is not None:
            # Lista de arquivos copiados (Ctrl+C em arquivos no Explorer)
            if isinstance(dados, list):
                resultado["type"] = "files"
                resultado["files"] = [str(f) for f in dados]
                return resultado

            # Imagem copiada (print screen, screenshot, etc)
            resultado["type"] = "image"
            resultado["image"] = dados
            return resultado

    except Exception:
        pass

    # ── Tenta texto ────────────────────────────────────────────────
    try:
        import pyperclip
        texto = pyperclip.paste()
        if texto and texto.strip():
            resultado["type"] = "text"
            resultado["content"] = texto.strip()
            return resultado
    except Exception:
        pass

    return resultado


def _truncar(conteudo: str, limite: int = 3000) -> str:
    """Trunca conteúdo longo com aviso."""
    if len(conteudo) > limite:
        return conteudo[:limite] + "\n\n[... conteúdo truncado ...]"
    return conteudo


# =================================================================================================================
#                      TOOL DO AGENTE
# =================================================================================================================

@tool
def ler_clipboard() -> str:
    """
    Lê e processa o conteúdo atual do clipboard do usuário.

    Use esta tool quando o usuário:
    - Mencionar 'clipboard', 'control c', 'ctrl+c', 'copiei', 'copiei isso'
    - Pedir para ler, analisar ou interpretar algo que copiou
    - Disser 'olha isso', 'leia isso', 'o que está no meu clipboard'
    - Quiser que você analise um arquivo, imagem ou texto que acabou de copiar

    Suporta: texto simples, imagens (OCR automático), PDFs, DOCX, PPTX, XLSX, PNG, JPG, etc.
    O conteúdo lido ficará disponível durante toda a conversa.
    NÃO diga que formatos não são suportados sem tentar esta tool primeiro.
    """
    dados = _capturar_clipboard()

    # ── Clipboard vazio ────────────────────────────────────────────
    if dados["type"] == "empty":
        return (
            "❌ Clipboard está vazio. "
            "Por favor copie algum conteúdo com Ctrl+C e tente novamente."
        )

    # ── Texto simples ──────────────────────────────────────────────
    if dados["type"] == "text":
        conteudo = dados["content"]
        nome = "Texto do Clipboard"

        if _on_content_read:
            _on_content_read(conteudo, nome)

        return f"📋 **{nome}:**\n\n{_truncar(conteudo)}"

    # ── Imagem ─────────────────────────────────────────────────────
    if dados["type"] == "image":
        print("🖼️  Processando imagem do clipboard com OCR...")
        texto = _ocr_imagem(dados["image"])

        if not texto or not texto.strip():
            return (
                "🖼️  Imagem capturada mas não foi possível extrair texto. "
                "A imagem pode não conter texto ou estar em baixa qualidade."
            )

        nome = "Imagem do Clipboard (OCR)"

        if _on_content_read:
            _on_content_read(texto, nome)

        return f"🖼️  **{nome}:**\n\n{_truncar(texto)}"

    # ── Arquivos copiados ──────────────────────────────────────────
    if dados["type"] == "files":
        arquivos = dados["files"]

        if not arquivos:
            return "❌ Nenhum arquivo encontrado no clipboard."

        extensoes_suportadas = {
            '.pdf', '.docx', '.doc', '.pptx', '.ppt',
            '.xlsx', '.xls', '.html', '.htm', '.md', '.txt',
            '.png', '.jpg', '.jpeg', '.bmp', '.tiff'
        }

        resultados = []

        for caminho in arquivos:
            path = Path(caminho)

            if not path.exists():
                resultados.append(f"❌ Arquivo não encontrado: {path.name}")
                continue

            ext = path.suffix.lower()

            # Arquivo de texto simples
            if ext in {'.txt', '.md'}:
                try:
                    conteudo = path.read_text(encoding='utf-8')
                    if _on_content_read:
                        _on_content_read(conteudo, path.name)
                    resultados.append(f"📄 **{path.name}:**\n\n{_truncar(conteudo)}")
                except Exception as e:
                    resultados.append(f"❌ Erro ao ler {path.name}: {str(e)}")

            # Arquivo suportado pelo Docling
            elif ext in extensoes_suportadas:
                print(f"⚙️  Processando {path.name} com Docling...")
                conteudo = _processar_arquivo_docling(caminho)

                if conteudo and len(conteudo) > 10:
                    if _on_content_read:
                        _on_content_read(conteudo, path.name)
                    resultados.append(f"📄 **{path.name}:**\n\n{_truncar(conteudo)}")
                else:
                    resultados.append(
                        f"❌ Não foi possível extrair conteúdo de {path.name}"
                    )

            else:
                resultados.append(
                    f"⚠️  Formato não suportado: {path.name} ({ext})\n"
                    f"   Formatos aceitos: PDF, DOCX, PPTX, XLSX, HTML, MD, TXT"
                )

        if not resultados:
            return "❌ Nenhum arquivo pôde ser processado."

        return "\n\n---\n\n".join(resultados)

    return "❌ Tipo de conteúdo não reconhecido no clipboard."