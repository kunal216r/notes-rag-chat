"""Document loaders for supported file types.

Supported formats: .pdf, .docx, .txt, .md
"""

from pathlib import Path
from typing import List

import docx2txt
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def validate_file_name(filename: str) -> None:
    """Raise ValueError if the file extension is not supported."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{Path(filename).suffix}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )


def _extract_pdf_pages(path: Path) -> List[str]:
    """Extract non-empty text per PDF page."""
    reader = PdfReader(str(path))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(text)
    return pages


def _extract_docx_pages(path: Path) -> List[str]:
    """Extract DOCX text; DOCX has no reliable per-page text extraction."""
    text = docx2txt.process(str(path))
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    return ["\n".join(lines)]


def _extract_text_pages(path: Path) -> List[str]:
    """Extract plain-text / markdown pages."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    return ["\n".join(lines)]


def extract_text_from_file(path: Path) -> List[str]:
    """Return a list of page texts for the given file path.

    Raises:
        ValueError: If the file extension is not supported.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf_pages(path)
    if suffix == ".docx":
        return _extract_docx_pages(path)
    if suffix in (".txt", ".md"):
        return _extract_text_pages(path)
    raise ValueError(
        f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )
