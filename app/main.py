from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import uuid

from app.agent.agent_factory import build_agent
from app.rag.nodes import process_and_index_document
from app.agent.tools.list_docs_tool import list_documents


app = FastAPI(title="JFQ RAG Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("app/data/uploads")
DATA_DIR.mkdir(parents=True, exist_ok=True)

agent = build_agent()

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix
    doc_id = str(uuid.uuid4())
    save_path = DATA_DIR / f"{doc_id}{ext}"

    with open(save_path, "wb") as f:
        f.write(await file.read())

    return {"status": "ok", "doc_id": doc_id, "filename": file.filename}

@app.post("/index/{doc_id}")
def index_document(doc_id: str):
    file_path = next((f for f in DATA_DIR.iterdir() if f.stem == doc_id), None)
    if not file_path:
        raise HTTPException(status_code=404, detail="Documento no encontrado")

    chunks_indexed = process_and_index_document(file_path)
    return {"status": "ok", "indexed_chunks": chunks_indexed}

@app.get("/documents")
def get_documents():
    return list_documents.run(tool_input={}) # Is it necessary? check later...
#######################################################################

# Si querés usarla como tool → list_documents.run()
# Si querés usar su función original → list_documents.func()
#######################################################################

@app.post("/ask")
async def ask_agent(query: str = Form(...)):
    response = agent.invoke({"input": query})
    return {"query": query, "response": response}

@app.get("/")
def root():
    return {"message": "RAG + JFQ Agent is ON 🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀"}
