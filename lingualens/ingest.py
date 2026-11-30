"""
Document & Multi-Review Ingestion Utilities.

Supports TXT, PDF, DOCX, CSV, XLSX, and structured review splitting.
"""

from io import BytesIO
import re


def extract_document_text(uploaded) -> str:
    """Extract plain text from an uploaded file-like object with `.name` and `.getvalue()`."""
    data = uploaded.getvalue()
    name = uploaded.name.lower()

    if not data:
        raise ValueError(f"Uploaded file '{uploaded.name}' is empty.")

    if name.endswith(".txt"):
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                text = data.decode(enc).strip()
                if not text:
                    raise ValueError("The text file is empty.")
                return text
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace").strip()

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if not text:
            raise ValueError("No extractable text found in PDF (it may be scanned images).")
        return text

    if name.endswith(".docx"):
        from docx import Document

        doc = Document(BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
        if not text:
            raise ValueError("No extractable paragraphs found in DOCX.")
        return text

    if name.endswith(".doc"):
        raise ValueError("Legacy .doc files are unsupported. Convert to .docx, .pdf, or .txt.")

    if name.endswith((".csv", ".xlsx", ".xls")):
        raise ValueError("Upload CSV/XLSX files in the Batch Intelligence Hub.")

    raise ValueError(f"Unsupported document format: '{uploaded.name}'.")


def split_reviews(text: str) -> list[dict]:
    """
    Split a multi-review document into individual review records.
    Supports:
      - Explicit headers: 'Review 1', 'Review #02 — Hindi', '[Review 3]'
      - Markdown/divider blocks separated by '---'
      - Paragraph breaks (double newline)
    """
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    header_re = re.compile(
        r"(?im)^[ \t#>*_\[]*review(?:[ \t]+(?:no\.?|number))?[ \t]*#?[ \t]*(\d+)[^\n]*$"
    )
    matches = list(header_re.finditer(cleaned))
    if matches:
        reviews = []
        for idx, m in enumerate(matches):
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            body = re.sub(r"^[\s#>*_\-]+", "", cleaned[start:end]).strip()
            if body:
                reviews.append({"review_id": int(m.group(1)), "text": body})
        if reviews:
            return reviews

    if "\n---\n" in cleaned:
        parts = [p.strip() for p in cleaned.split("\n---\n") if p.strip()]
        return [{"review_id": i, "text": p} for i, p in enumerate(parts, 1)]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    return [{"review_id": i, "text": p} for i, p in enumerate(paragraphs, 1)]
