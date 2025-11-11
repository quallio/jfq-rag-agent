import io
from PyPDF2 import PdfReader
import docx

def extract_text_from_pdf_bytes(b: bytes) -> str:
    reader = PdfReader(io.BytesIO(b))
    return "\n".join([page.extract_text() or "" for page in reader.pages])

def extract_text_from_docx_bytes(b: bytes) -> str:
    f = io.BytesIO(b)
    document = docx.Document(f)
    return "\n".join([p.text for p in document.paragraphs if p.text])

def extract_text_from_txt_bytes(b: bytes, encoding="utf-8") -> str:
    return b.decode(encoding, errors="ignore")
