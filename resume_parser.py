from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_resume_text(filename, content):
    extension = Path(filename).suffix.lower()
    if not content:
        raise ValueError("The uploaded file is empty.")
    if extension not in {".pdf", ".docx", ".txt"}:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX, or TXT resume.")

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif extension == ".docx":
            document = Document(BytesIO(content))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                paragraphs.extend(
                    " | ".join(cell.text for cell in row.cells)
                    for row in table.rows
                )
            text = "\n".join(paragraphs)
        elif extension == ".txt":
            text = content.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError, ValueError, PdfReadError, BadZipFile, PackageNotFoundError, KeyError) as exc:
        raise RuntimeError("Could not read the uploaded file. Check that it is a valid PDF, DOCX, or TXT.") from exc

    text = text.strip()
    if not text:
        raise ValueError(
            "No text could be extracted. The PDF may be scanned; use a text-based PDF or DOCX/TXT file."
        )
    return text
