from pydantic import BaseModel

import os
from typing import Annotated, List, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams


class Memory(BaseModel):
    """Representa uma única memória de longo prazo.

    EPISODIC: Experiências pessoais e preferências específicas do usuário
              (ex: "Usuário prefere companhias aéreas Delta", "Usuário visitou Paris ano passado")

    SEMANTIC: Conhecimento geral de domínio e fatos
              (ex: "Singapura requer passaporte", "Tóquio tem excelente transporte público")
    """
    content: str
    memory_type: Literal["episodic", "semantic"]


# ── Configuração do modelo de embeddings ──────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"batch_size": 8, "normalize_embeddings": True}
)

VECTOR_SIZE = 384


# ── Qdrant ────────────────────────────────────────────────────────
client = QdrantClient(
    url="http://localhost:6333",
    check_compatibility=False
)
if not client.collection_exists("minhas_memorias"):
    client.create_collection(
        collection_name="minhas_memorias",
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

doc_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name="minhas_memorias",
    url="http://localhost:6333",
)


# =================================================================================================================
#                      TOOL RESPONSÁVEL POR SALVAR MEMÓRIA DE LONGO PRAZO
# =================================================================================================================

@tool
def store_memory_tool(
        memories: Annotated[List[Memory], "Lista de memórias que serão registradas no banco de dados"],
        config: RunnableConfig,
) -> str:
    """
    Salva informações e preferências do usuário para personalizar
    futuras interações.
    USE quando o usuário revelar informações pessoais, preferências
    de trabalho, contexto profissional ou qualquer dado relevante
    para análises futuras.
    Classifique como episodic para experiências específicas
    e semantic para preferências e fatos gerais.
    """
    configurable = config.get("configurable", {})
    user_id = configurable.get("user_id", None)
    thread_id = configurable.get("thread_id", None)

    try:
        list_memories_to_list_documents = []
        for mem in memories:
            list_memories_to_list_documents.append(Document(
                page_content=mem.content,
                metadata={
                    "memory_type": mem.memory_type,
                    "user_id": user_id,
                    "thread_id": thread_id
                }
            ))

        QdrantVectorStore.from_documents(
            documents=list_memories_to_list_documents,
            embedding=embeddings,
            collection_name="minhas_memorias",
            url="http://localhost:6333",
            api_key=os.getenv("QDRANT_API_KEY"),
        )

        return f"Memórias registradas com sucesso: {memories}"
    except Exception as e:
        return f"Erro no armazenamento das memórias: {str(e)}"


# =================================================================================================================
#                      TOOL RESPONSÁVEL POR RECUPERAR MEMÓRIA DE LONGO PRAZO
# =================================================================================================================

@tool
def retrieve_memories_tool(
        query: Annotated[str, "Consulta para recuperar memórias similares do usuário"],
        memory_type: Annotated[List[Literal["episodic", "semantic"]], "Tipos de memória a recuperar"],
        limit: Annotated[int, "Número inteiro de memórias a recuperar. Use sempre o número 5."],
        config: RunnableConfig,
) -> str:
    """
    Recupera informações e preferências salvas do usuário.
    USE NO INÍCIO de cada conversa para personalizar as respostas
    com base no histórico do usuário antes de qualquer análise.
    """
    configurable = config.get("configurable", {})
    user_id = configurable.get("user_id")

    try:
        filter_conditions = []

        if user_id:
            filter_conditions.append(
                models.FieldCondition(
                    key="metadata.user_id",
                    match=models.MatchValue(value=user_id)
                )
            )

        if memory_type:
            filter_conditions.append(
                models.FieldCondition(
                    key="metadata.memory_type",
                    match=models.MatchAny(any=memory_type)
                )
            )

        qdrant_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        memorias_similares = doc_store.similarity_search(
            query=query,
            k=limit,
            filter=qdrant_filter
        )

        response = []
        if memorias_similares:
            response.append("Memórias de longo prazo:")
            for doc in memorias_similares:
                tipo_memoria = doc.metadata.get("memory_type", "desconhecido")
                response.append(f"- [{tipo_memoria}] {doc.page_content}")

        return "\n".join(response) if response else "Nenhuma memória relevante encontrada."

    except Exception as e:
        return f"Erro ao recuperar memórias: {str(e)}"