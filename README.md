# 🗂️ Atlas — Assistente de Análise de Documentos com Memória e RAG

Assistente de IA conversacional especializado em análise e interpretação de documentos,
com memória persistente entre sessões, base de conhecimento RAG via MongoDB Atlas,
leitura inteligente de clipboard e ingestão automática de documentos.

## ✨ Funcionalidades

- 🧠 **Memória de longo prazo** — lembra preferências e experiências entre conversas via Qdrant
- 📚 **Base de conhecimento RAG** — busca híbrida (semântica + texto) em documentos indexados no MongoDB Atlas
- 📋 **Leitura de clipboard** — processa automaticamente texto, PDF, PNG, JPG, DOCX e outros formatos copiados
- 👁️ **Ingestão automática** — monitora a pasta `documents/` e indexa novos arquivos em segundo plano
- 🗂️ **Ciclo de vida de documentos** — permanent, temporary (7 dias) e session (apaga ao encerrar)
- 💬 **Sumarização automática** — comprime o histórico de conversa para economizar tokens


## 🛠️ Tecnologias

| Tecnologia | Uso |
|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Orquestração do agente |
| [Groq](https://groq.com) | LLM — llama-3.3-70b-versatile |
| [MongoDB Atlas](https://www.mongodb.com/atlas) | RAG e busca vetorial |
| [Qdrant](https://qdrant.tech) | Memória de longo prazo |
| [Docling](https://github.com/DS4SD/docling) | Processamento de documentos e OCR |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | OCR para PDFs de imagem e PNG |
| [HuggingFace](https://huggingface.co) | Embeddings locais gratuitos (all-MiniLM-L6-v2) |
| [uv](https://docs.astral.sh/uv/) | Gerenciador de pacotes e ambiente virtual |

## 📋 Pré-requisitos

- Python 3.13+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) instalado
- [Docker](https://www.docker.com) para rodar o Qdrant localmente
- Conta no [MongoDB Atlas](https://www.mongodb.com/atlas) (free tier M0)
- Conta no [Groq](https://console.groq.com) (free tier)

## 🚀 Instalação

### 1. Clone o repositório
```bash
git clone https://github.com/seu-usuario/agente_viagem_com_memoria.git
cd agente_viagem_com_memoria
```

### 2. Instale as dependências
```bash
uv sync
```

### 3. Configure as variáveis de ambiente
```bash
cp .env.example .env
```
Edite o `.env` com suas credenciais.

### 4. Suba o Qdrant localmente
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 5. Configure os índices no MongoDB Atlas

No Atlas UI, acesse **Search & Vector Search** e crie dois índices na collection `chunks`:

**Vector Index** — nome: `vector_index`
```json
{
  "fields": [{
    "type": "vector",
    "path": "embedding",
    "numDimensions": 384,
    "similarity": "cosine"
  }]
}
```

**Text Index** — nome: `text_index`
```json
{
  "mappings": {
    "dynamic": false,
    "fields": {
      "content": { "type": "string" }
    }
  }
}
```

### 6. Execute o agente
```bash
uv run python worflow.py
```

## 📁 Estrutura do projeto