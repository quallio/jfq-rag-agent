from langchain_core.tools import tool
from langchain.chat_models import init_chat_model

from app.rag.chroma_store import STORE


llm = init_chat_model(model="llama3.2:1b", model_provider="ollama", temperature=0.0)

@tool
def summarize_document(query: str):
    """Resume la información relacionada con una consulta."""
    results = STORE.similarity_search(query, k=3)
    context = "\n".join([doc.page_content for doc in results])
    summary = llm.invoke(f"Resumí de forma breve y clara:\n{context}")
    return summary
