from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pathlib import Path
from app.rag.extractor import (
    extract_text_from_pdf_bytes,
    extract_text_from_docx_bytes,
    extract_text_from_txt_bytes,
)
from app.rag.chroma_store import STORE

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

def extract_text(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    content = file_path.read_bytes()
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(content)
    elif ext == ".docx":
        return extract_text_from_docx_bytes(content)
    else:
        return extract_text_from_txt_bytes(content)

def split_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)

def index_chunks(chunks: list[str], doc_id: str, filename: str):
    docs = [
        Document(page_content=c, metadata={"doc_id": doc_id, "filename": filename})
        for c in chunks
    ]
    STORE.add_documents(docs)
    return len(chunks)

def process_and_index_document(file_path: Path):
    text = extract_text(file_path)
    chunks = split_text(text)
    indexed_count = index_chunks(chunks, file_path.stem, file_path.name)
    return indexed_count
