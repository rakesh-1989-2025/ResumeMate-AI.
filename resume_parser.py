from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import AppConfig


def extract_resume_text(filename, content, content_type=None):
    extension = Path(filename).suffix.lower()
    if not content:
        raise ValueError("The uploaded file is empty.")
    config = AppConfig.from_env()
    if len(content) > config.max_upload_bytes:
        raise ValueError("The uploaded file exceeds the configured size limit.")
    if extension not in {".pdf", ".docx", ".txt"}:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX, or TXT resume.")

    expected_content_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
    }
    if content_type and content_type.strip().lower() != expected_content_types[extension]:
        raise ValueError("The uploaded file type does not match its filename.")

    try:
        if extension == ".pdf":
            if b"%PDF-" not in content[:1024]:
                raise ValueError("The uploaded file is not a valid PDF.")
            reader = PdfReader(BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif extension == ".docx":
            with ZipFile(BytesIO(content)) as archive:
                entries = set(archive.namelist())
                if "[Content_Types].xml" not in entries or "word/document.xml" not in entries:
                    raise ValueError("The uploaded file is not a valid DOCX document.")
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
    if len(text) > config.max_resume_chars:
        raise ValueError("The resume exceeds the configured character limit.")
    return text
