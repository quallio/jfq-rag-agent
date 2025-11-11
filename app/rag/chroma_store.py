import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

ollama_emb = OllamaEmbeddings(
    model=os.getenv("EMBED_MODEL", "mxbai-embed-large"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
)

STORE = Chroma(
    collection_name="data_rag",
    embedding_function=ollama_emb,
    persist_directory="chroma_db",
)
