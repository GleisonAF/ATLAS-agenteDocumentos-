import logging
logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s"
)

from dotenv import load_dotenv
load_dotenv()

import os
from datetime import datetime
from watcher import iniciar_watcher, encerrar_watcher
from clipboard_tool import ler_clipboard, set_content_callback
from prompt import get_system_prompt
from banco_persistencia import memory_db
from langgraph.prebuilt.chat_agent_executor import AgentState

from tools import buscar_conteudo_completo_site
from memorias import store_memory_tool, retrieve_memories_tool
from rag_mongodb import search_knowledge_base

from langchain_core.messages import RemoveMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END

# =================================================================================================================
#                      CONFIGURAÇÕES
# =================================================================================================================

GROQ_MODEL = "llama-3.3-70b-versatile"
LIMITE_MENSAGENS_PARA_SUMARIZACAO = 10
summarizer = ChatGroq(model=GROQ_MODEL, temperature=0.3)

# =================================================================================================================
#                      CONTEXTO DE SESSÃO — arquivos lidos via clipboard
# =================================================================================================================

_contexto_sessao = []


def adicionar_contexto_sessao(conteudo: str, nome: str = "arquivo"):
    """Salva conteúdo lido no contexto persistente da sessão."""
    _contexto_sessao.append(f"### {nome}\n{conteudo}")
    print(f"💾 Conteúdo de '{nome}' salvo no contexto da sessão\n")


set_content_callback(adicionar_contexto_sessao)

# =================================================================================================================
#                      AGENTE DE VIAGEM
# =================================================================================================================

def criar_agente():
    """Cria o agente com o prompt atualizado."""
    return create_react_agent(
        model=ChatGroq(model=GROQ_MODEL, temperature=0.7),
        tools=[
            buscar_conteudo_completo_site,
            store_memory_tool,
            retrieve_memories_tool,
            search_knowledge_base,
            ler_clipboard,
        ],
        state_schema=AgentState,
        checkpointer=memory_db,
        prompt=get_system_prompt(_contexto_sessao)
    )


# =================================================================================================================
#                      SUMARIZAÇÃO
# =================================================================================================================

def summarize_conversation(state: AgentState, config: RunnableConfig) -> AgentState:
    messages = state["messages"]
    if len(messages) < LIMITE_MENSAGENS_PARA_SUMARIZACAO:
        return state

    print(">>>> Nó de sumarização ativado!")
    system_prompt = """
    Você é um sumarizador de conversas. Crie um resumo conciso da conversa anterior.
    O resumo deve:
    1. Destacar tópicos principais, preferências e decisões tomadas
    2. Incluir quaisquer detalhes específicos mencionados
    3. Anotar quaisquer perguntas pendentes
    4. Ser conciso mas informativo
    Formate como um parágrafo narrativo breve.
    """
    message_content = "\n".join(
        [
            f"{'Usuário' if isinstance(msg, HumanMessage) else 'Assistente'}: {msg.content}"
            for msg in messages
        ]
    )
    summary_response = summarizer.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Por favor, resuma esta conversa:\n\n{message_content}")
    ])
    summary_message = SystemMessage(
        content=f"Resumo da conversa até agora:\n\n{summary_response.content}\n\nContinue a conversa baseado neste resumo."
    )
    remove_messages = [RemoveMessage(id=msg.id) for msg in messages if msg.id is not None]
    return {"messages": [*remove_messages, summary_message, messages[-1]]}


# =================================================================================================================
#                      GRAFO PRINCIPAL
# =================================================================================================================

def build_workflow():
    agente_viagem = criar_agente()

    grafo_principal = StateGraph(state_schema=AgentState)
    grafo_principal.add_node("sumariza_memoria", summarize_conversation)
    grafo_principal.add_node("agente_viagem", agente_viagem)
    grafo_principal.add_edge(START, "sumariza_memoria")
    grafo_principal.add_edge("sumariza_memoria", "agente_viagem")
    grafo_principal.add_edge("agente_viagem", END)

    return grafo_principal.compile(checkpointer=memory_db)


workflow = build_workflow()


# =================================================================================================================
#                      STREAM
# =================================================================================================================

def obter_resposta(workflow, pergunta, configuracao):
    """Executa o workflow e retorna apenas a última resposta do assistente."""
    ultima_resposta = None

    for chunk in workflow.stream(
        {"messages": [HumanMessage(content=pergunta)]},
        config=configuracao,
        stream_mode="updates",
    ):
        for key, value in chunk.items():
            if isinstance(value, dict) and "messages" in value:
                for msg in value["messages"]:
                    if type(msg).__name__ == "AIMessage" and msg.content and not getattr(msg, "tool_calls", []):
                        ultima_resposta = msg.content

    return ultima_resposta


# =================================================================================================================
#                      MAIN
# =================================================================================================================

if __name__ == "__main__":
    configuracao = {"configurable": {"thread_id": "conversa_1", "user_id": "Gustavo"}}

    observer = iniciar_watcher(
        pasta="./documents",
        mongo_uri=os.getenv("MONGODB_URI"),
        database=os.getenv("MONGODB_DATABASE", "rag_db"),
        collection=os.getenv("MONGODB_COLLECTION_CHUNKS", "chunks"),
    )

    print("\n" + "=" * 40)
    print("INICIANDO ATLAS")
    print("Digite 'sair' para encerrar.")
    print("Digite 'limpar' para nova conversa.")
    print("=" * 40)

    try:
        while True:
            pergunta = input("\n👤 VOCÊ: ").strip()

            if not pergunta:
                continue

            if pergunta.lower() == "sair":
                break

            if pergunta.lower() == "limpar":
                _contexto_sessao.clear()
                configuracao["configurable"]["thread_id"] = f"conversa_{datetime.now().timestamp()}"
                print("✅ Histórico e contexto limpos — nova conversa iniciada\n")
                continue

            try:
                workflow = build_workflow()
                resposta = obter_resposta(workflow, pergunta, configuracao)

                if resposta:
                    print(f"\n🤖 ASSISTENTE:\n   {resposta}")
                    print("=" * 80)
                else:
                    print("\n⚠️  Nenhuma resposta recebida.")

            except Exception as e:
                print(f"\n⚠️  Erro ao processar resposta: {e}")
                print("Por favor, tente novamente.")

    finally:
        encerrar_watcher(
            observer=observer,
            mongo_uri=os.getenv("MONGODB_URI"),
            database=os.getenv("MONGODB_DATABASE", "rag_db"),
            collection=os.getenv("MONGODB_COLLECTION_CHUNKS", "chunks"),
        )
        print("\n" + "*" * 40)
        print("CONVERSA E WATCHER FINALIZADOS")
        print("*" * 40 + "\n")