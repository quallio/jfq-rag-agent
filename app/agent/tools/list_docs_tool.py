from langchain_core.tools import tool
import os

@tool
def list_documents():
    """Lista los documentos subidos disponibles para consulta."""
    files = os.listdir("app/data/uploads")
    if not files:
        return "No hay documentos disponibles."
    return "Documentos disponibles:\n" + "\n".join(files)
