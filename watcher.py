"""
Monitora a pasta documents/ com subpastas por ciclo de vida.

Estrutura:
  documents/
  ├── permanent/   → nunca apaga
  ├── temporary/   → apaga após 7 dias
  └── session/     → apagado ao encerrar o agente
"""

import time
import logging
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

logger = logging.getLogger(__name__)

EXTENSOES_SUPORTADAS = {
    ".pdf", ".docx", ".doc", ".pptx", ".xlsx",
    ".md", ".txt", ".html", ".mp3", ".wav", ".m4a",
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff"
}

PASTAS = {
    "permanent": None,
    "temporary": 7,
    "session": 0,
}

_arquivos_processados = set()

import threading

def _ingerir_arquivo(caminho: Path):
    """Ingere arquivo em thread separada para não bloquear a conversa."""
    def _executar():
        print(f"\n📄 Novo arquivo detectado: {caminho.name}")
        print(f"⚙️  Ingestão iniciada em segundo plano...")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "ingestion.ingest", "-d", str(caminho.parent)],
                capture_output=False,
                text=True,
            )
            if result.returncode == 0:
                print(f"\n✅ Ingestão concluída em segundo plano: {caminho.name}\n")
            else:
                print(f"\n❌ Erro na ingestão em segundo plano: {caminho.name}\n")
        except Exception as e:
            print(f"\n❌ Erro ao executar ingestão: {str(e)}\n")

    thread = threading.Thread(target=_executar, daemon=True)
    thread.start()


def _get_arquivos_no_mongodb(mongo_uri: str, database: str, collection: str) -> set:
    """Retorna conjunto de file_paths já indexados no MongoDB."""
    try:
        import certifi
        from pymongo import MongoClient

        client = MongoClient(mongo_uri, tlsCAFile=certifi.where())
        col = client[database][collection]

        # Busca todos os source paths já indexados
        docs = col.distinct("metadata.file_path")
        client.close()

        return set(docs)

    except Exception as e:
        print(f"⚠️  Não foi possível verificar arquivos já indexados: {str(e)}")
        return set()


def _ingerir_arquivos_pendentes(
    pasta: str,
    mongo_uri: str = None,
    database: str = "rag_db",
    collection: str = "chunks",
):
    def _executar():
        base = Path(pasta)
        ja_indexados = set()

        if mongo_uri:
            print("🔍 Verificando arquivos já indexados no MongoDB...")
            ja_indexados = _get_arquivos_no_mongodb(mongo_uri, database, collection)

        pendentes = []

        for nome in PASTAS:
            subpasta = base / nome
            if not subpasta.exists():
                continue
            for arquivo in subpasta.iterdir():
                if not arquivo.is_file():
                    continue
                if arquivo.suffix.lower() not in EXTENSOES_SUPORTADAS:
                    continue
                if arquivo.name.startswith("~") or arquivo.name.startswith("."):
                    continue
                arquivo_str = str(arquivo)
                if arquivo_str in ja_indexados:
                    print(f"   ✓ Já indexado: {arquivo.name}")
                    _arquivos_processados.add(arquivo_str)
                    continue
                pendentes.append(arquivo)

        if not pendentes:
            print("✅ Todos os arquivos já estão indexados\n")
            return

        print(f"\n📂 Encontrados {len(pendentes)} arquivo(s) pendente(s) — ingerindo em segundo plano:")
        for arquivo in pendentes:
            print(f"   → {arquivo.parent.name}/{arquivo.name}")
        print()

        for arquivo in pendentes:
            _arquivos_processados.add(str(arquivo))
            # Cada arquivo em sua própria thread
            def _ing(a=arquivo):
                print(f"\n📄 Ingerindo: {a.name}")
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "ingestion.ingest", "-d", str(a.parent)],
                        capture_output=False,
                        text=True,
                    )
                    if result.returncode == 0:
                        print(f"\n✅ Ingestão concluída: {a.name}\n")
                    else:
                        print(f"\n❌ Erro na ingestão: {a.name}\n")
                except Exception as e:
                    print(f"\n❌ Erro: {str(e)}\n")

            threading.Thread(target=_ing, daemon=True).start()

    threading.Thread(target=_executar, daemon=True).start()


class _DocumentHandler(FileSystemEventHandler):

    def _processar(self, caminho: Path):
        if caminho.suffix.lower() not in EXTENSOES_SUPORTADAS:
            return
        if caminho.name.startswith("~") or caminho.name.startswith("."):
            return
        if str(caminho) in _arquivos_processados:
            return
        _arquivos_processados.add(str(caminho))
        time.sleep(2)
        _ingerir_arquivo(caminho)

    def on_created(self, event):
        if not event.is_directory:
            self._processar(Path(event.src_path))

    def on_moved(self, event):
        if not event.is_directory:
            self._processar(Path(event.dest_path))


def limpar_documentos_expirados(mongo_uri: str, database: str, collection: str):
    """Remove chunks de documentos temporários expirados e de sessão do MongoDB."""
    import certifi
    from pymongo import MongoClient

    try:
        client = MongoClient(mongo_uri, tlsCAFile=certifi.where())
        col = client[database][collection]

        agora = datetime.now(timezone.utc)

        result_session = col.delete_many({
            "metadata.lifecycle": "session"
        })

        result_temp = col.delete_many({
            "metadata.lifecycle": "temporary",
            "metadata.expires_at": {"$lt": agora.isoformat()}
        })

        total = result_session.deleted_count + result_temp.deleted_count
        if total > 0:
            print(f"🗑️  Removidos {total} chunks expirados do MongoDB\n")

        client.close()

    except Exception as e:
        print(f"⚠️  Erro ao limpar documentos expirados: {str(e)}")


def limpar_arquivos_sessao(pasta: str = "./documents/session"):
    """Remove arquivos físicos da pasta session."""
    path = Path(pasta)
    if not path.exists():
        return
    for arquivo in path.iterdir():
        if arquivo.is_file():
            arquivo.unlink()
            print(f"🗑️  Arquivo de sessão removido: {arquivo.name}")


def iniciar_watcher(
    pasta: str = "./documents",
    mongo_uri: str = None,
    database: str = "rag_db",
    collection: str = "chunks",
) -> Observer:
    """Inicia o watcher, cria subpastas, ingere pendentes e monitora novos."""
    base = Path(pasta)

    # Cria subpastas
    for nome in PASTAS:
        (base / nome).mkdir(parents=True, exist_ok=True)

    # Limpa expirados ao iniciar
    if mongo_uri:
        limpar_documentos_expirados(mongo_uri, database, collection)

    # Ingere arquivos que foram adicionados com o programa fechado
    _ingerir_arquivos_pendentes(pasta, mongo_uri, database, collection)

    # Inicia monitoramento de novos arquivos
    handler = _DocumentHandler()
    observer = Observer()

    for nome in PASTAS:
        observer.schedule(handler, str(base / nome), recursive=False)

    observer.start()

    print(f"👁️  Watcher iniciado — monitorando {pasta}/")
    print(f"   📁 permanent/ → documentos permanentes")
    print(f"   📁 temporary/ → expira em 7 dias")
    print(f"   📁 session/   → apagado ao encerrar\n")

    return observer


def encerrar_watcher(
    observer: Observer,
    mongo_uri: str = None,
    database: str = "rag_db",
    collection: str = "chunks",
    pasta: str = "./documents",
):
    """Encerra o watcher e limpa documentos de sessão."""
    observer.stop()
    observer.join()

    if mongo_uri:
        limpar_documentos_expirados(mongo_uri, database, collection)

    limpar_arquivos_sessao(f"{pasta}/session")
    print("👁️  Watcher encerrado e sessão limpa")