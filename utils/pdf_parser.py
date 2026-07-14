"""Extract text from an uploaded resume PDF (raw bytes -> plain text).

This runs in the API layer BEFORE the graph is invoked -- the graph's
`parse_resume` node only cleans/validates text that's already been
extracted here, since PDF bytes shouldn't live inside checkpointed
LangGraph state.
"""
from io import BytesIO
from pypdf import PdfReader


def extract_resume_text(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    raw = "\n".join(pages)

    if not raw.strip():
        raise ValueError(
            "No extractable text found in this PDF. It may be a scanned "
            "image-based resume -- try a text-based PDF instead."
        )
    return raw
