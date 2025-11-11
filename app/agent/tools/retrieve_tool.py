from langchain_core.tools import tool
from app.rag.chroma_store import STORE

@tool
def retrieve(query: str):
    """Busca información relevante en la base vectorial."""
    results = STORE.similarity_search(query, k=3)
    context = "\n".join([f"- {doc.page_content}" for doc in results])
    return f"Contexto recuperado:\n{context}"


# from langchain_core.tools import tool
# from app.rag.retriever import retrieve_relevant_chunks  # o tu función interna

# @tool
# def retrieve(query: str) -> str:
#     """Retrieve relevant information from indexed documents using a similarity search."""
#     results = retrieve_relevant_chunks(query)
#     if not results:
#         return "No relevant information found."
#     return "\n\n".join([f"- {r}" for r in results])
