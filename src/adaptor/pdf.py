"""PDF text extraction via pypdf (text-based PDFs only)."""
from __future__ import annotations

import base64
import io


def extract_text_from_b64_pdf(b64_data: str) -> str:
    """
    Decode a base64 PDF and return its text content, one section per page.
    Raises ValueError if pypdf cannot read the file.
    """
    from pypdf import PdfReader  # lazy import — only needed for document blocks

    raw = base64.b64decode(b64_data)
    reader = PdfReader(io.BytesIO(raw))

    pages: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(f"[Page {i}]\n{text}")

    if not pages:
        return "[Document contained no extractable text]"

    return "\n\n".join(pages)


def document_block_to_text(block) -> str:
    """
    Convert a DocumentBlock to a plain-text representation suitable for
    injection into a Groq message as a <document> XML section.
    """
    src = block.source
    title_line = f"<title>{block.title}</title>\n" if block.title else ""
    context_line = f"<context>{block.context}</context>\n" if block.context else ""

    if src.media_type == "application/pdf":
        if src.type == "base64" and src.data:
            content = extract_text_from_b64_pdf(src.data)
        else:
            content = "[PDF from URL — cannot extract text server-side]"
    elif src.media_type in ("text/plain", "text/html", "text/markdown"):
        if src.type == "base64" and src.data:
            content = base64.b64decode(src.data).decode("utf-8", errors="replace")
        else:
            content = "[Text document from URL]"
    else:
        content = f"[Unsupported document type: {src.media_type}]"

    return (
        f"<document>\n"
        f"{title_line}"
        f"{context_line}"
        f"<content>\n{content}\n</content>\n"
        f"</document>"
    )
