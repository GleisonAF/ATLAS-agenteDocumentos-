"""
Tool de RAG usando MongoDB Atlas - integração com agente de viagens.
Busca híbrida (semântica + texto) nos documentos indexados.
"""

import os
import warnings
import logging
from dotenv import load_dotenv
from typing import Annotated
from langchain_core.tools import tool
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

load_dotenv()

# ── Configurações MongoDB ─────────────────────────────────────────
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "rag_db")
MONGODB_COLLECTION_CHUNKS = os.getenv("MONGODB_COLLECTION_CHUNKS", "chunks")
MONGODB_VECTOR_INDEX = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")
MONGODB_TEXT_INDEX = os.getenv("MONGODB_TEXT_INDEX", "text_index")

# ── Modelo de embeddings ──────────────────────────────────────────
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def _get_embedding(text: str) -> list[float]:
    return _model.encode(text, normalize_embeddings=True).tolist()


# Cliente singleton — cria apenas uma vez
_mongo_client = None

def _get_collection():
    global _mongo_client
    if _mongo_client is None:
        import certifi
        _mongo_client = MongoClient(
            MONGODB_URI,
            tlsCAFile=certifi.where()
        )
    db = _mongo_client[MONGODB_DATABASE]
    return db[MONGODB_COLLECTION_CHUNKS]

def _semantic_search(query: str, limit: int = 5) -> list[dict]:
    collection = _get_collection()
    query_embedding = _get_embedding(query)

    pipeline = [
        {
            "$vectorSearch": {
                "index": MONGODB_VECTOR_INDEX,
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": limit * 10,
                "limit": limit,
            }
        },
        {
            "$project": {
                "content": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
                "_id": 0,
            }
        },
    ]

    return list(collection.aggregate(pipeline))


def _text_search(query: str, limit: int = 5) -> list[dict]:
    collection = _get_collection()

    pipeline = [
        {
            "$search": {
                "index": MONGODB_TEXT_INDEX,
                "text": {"query": query, "path": "content"},
            }
        },
        {"$limit": limit},
        {
            "$project": {
                "content": 1,
                "metadata": 1,
                "score": {"$meta": "searchScore"},
                "_id": 0,
            }
        },
    ]

    return list(collection.aggregate(pipeline))


def _hybrid_search(query: str, limit: int = 5) -> list[dict]:
    semantic_results = _semantic_search(query, limit)
    text_results = _text_search(query, limit)

    k = 60
    scores: dict[str, dict] = {}

    for rank, doc in enumerate(semantic_results):
        key = doc["content"][:100]
        if key not in scores:
            scores[key] = {"doc": doc, "score": 0}
        scores[key]["score"] += 1 / (k + rank + 1)

    for rank, doc in enumerate(text_results):
        key = doc["content"][:100]
        if key not in scores:
            scores[key] = {"doc": doc, "score": 0}
        scores[key]["score"] += 1 / (k + rank + 1)

    sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in sorted_results[:limit]]


# =================================================================================================================
#                      TOOL DE RAG - BUSCA NA BASE DE CONHECIMENTO
# =================================================================================================================

@tool
def search_knowledge_base(
    query: Annotated[str, "Pergunta ou tema para buscar na base de conhecimento interna de documentos indexados"],
) -> str:
    """
    Busca informações na base de conhecimento interna (documentos indexados no MongoDB).
    USE ANTES de buscar na web para qualquer pergunta sobre documentos,
    relatórios, contratos ou qualquer conteúdo que possa estar indexado.
    Retorna trechos relevantes dos documentos mais similares à pergunta.
    """
    if not MONGODB_URI:
        return "Base de conhecimento não configurada (MONGODB_URI não definida)."

    try:
        results = _hybrid_search(query, limit=5)

        if not results:
            return "Nenhuma informação encontrada na base de conhecimento para esta consulta."

        response_parts = ["📚 **Base de Conhecimento Interna:**\n"]
        for i, doc in enumerate(results, 1):
            source = doc.get("metadata", {}).get("source", "Documento interno")
            content = doc.get("content", "").strip()
            response_parts.append(f"**[{i}] {source}**\n{content}\n")

        return "\n".join(response_parts)

    except Exception as e:
        print(f"ERRO RAG: {str(e)}")
        return f"Erro ao buscar na base de conhecimento: {str(e)}"