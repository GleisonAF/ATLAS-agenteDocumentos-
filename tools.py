from dotenv import load_dotenv
load_dotenv()

from typing import Annotated
import httpx
from markdownify import markdownify

from langchain_core.tools import tool


# =================================================================================================================
#                      TOOL RESPONSÁVEL POR PEGAR O CONTEÚDO DO SITE EM FORMATO MD
# =================================================================================================================

@tool
def buscar_conteudo_completo_site(url: Annotated[str, "url do site que deseja obter o conteúdo em formato markdown"]):
    """Extrai conteúdo completo de uma página web em formato markdown.
       USE APENAS quando search_knowledge_base não tiver a informação
       e você precisar de detalhes de uma URL específica mencionada pelo usuário.
       Não executa JavaScript. Timeout de 10 segundos.

    Args:
        url: URL completa da página web que deseja extrair o conteúdo (deve incluir http:// ou https://).

    Returns:
        String contendo o conteúdo da página convertido para markdown, ou mensagem de erro
        caso a requisição falhe (timeout, página não encontrada, erro de conexão, etc.).

    Note:
        - Utiliza um timeout de 10 segundos para evitar travamentos em sites lentos
        - Ideal para extrair conteúdo de artigos, blogs, documentações e páginas informativas
        - Não executa JavaScript, apenas extrai o HTML estático da página
    """
    MAX_CHARS = 3000  # Limite para não estourar o contexto do modelo
    try:
        with httpx.Client(timeout=10.0) as cli:
            response = cli.get(url)
            response.raise_for_status()
            content = markdownify(response.text)
            if len(content) > MAX_CHARS:
                content = content[:MAX_CHARS] + "\n\n[... conteúdo truncado ...]"
            return content
    except Exception as e:
        print(f"Aviso: Falha ao buscar o conteúdo completo da página para {url}: {str(e)}")
        return f"Aviso: Falha ao buscar o conteúdo completo da página para {url}: {str(e)}"


# =================================================================================================================
# =================================================================================================================