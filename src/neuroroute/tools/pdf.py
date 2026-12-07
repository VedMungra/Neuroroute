"""PDF input: the text of an attached PDF, cut into passages, and the few that bear on the
question.

pypdf (pure Python) reads the text layer; a scanned PDF without one has no text to read. Limits
keep a hostile or huge file from tying the server up: 10 MB, the first 50 pages, 200,000
characters, and 15 seconds of extraction. The passages most relevant to the question are
picked in two steps: word overlap narrows them to 24, then the router's embedding model
(local, free) ranks those.
"""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import Callable

import numpy as np

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 50
MAX_CHARS = 200_000
EXTRACT_TIMEOUT_S = 15
CHUNK_CHARS = 900
DEFAULT_PDF_QUESTION = "Summarise this document."

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of to in on for and or is are was were be by with as at from that this it its "  # noqa: SIM905
    "what which who whom when where why how do does did can could should would will "
    "i you he she they we my your his her their our me".split()
)


class PdfError(ValueError):
    """The file cannot be used: not a PDF, too big, unreadable, or no text in it."""


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def _extract(data: bytes) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages, total = [], 0
    for page in reader.pages[:MAX_PAGES]:
        text = " ".join((page.extract_text() or "").split())
        pages.append(text[: MAX_CHARS - total])
        total += len(pages[-1])
        if total >= MAX_CHARS:
            break
    return pages


async def extract_pages(data: bytes) -> list[str]:
    """The text of each page (whitespace collapsed), within the limits above."""
    if not is_pdf(data):
        raise PdfError("that file is not a PDF")
    if len(data) > MAX_PDF_BYTES:
        raise PdfError("the PDF is larger than 10 MB")
    try:
        pages = await asyncio.wait_for(asyncio.to_thread(_extract, data), EXTRACT_TIMEOUT_S)
    except TimeoutError as e:
        raise PdfError("the PDF took too long to read") from e
    except Exception as e:  # pypdf raises many kinds of errors on damaged files
        raise PdfError("the PDF could not be read") from e
    if not any(pages):
        raise PdfError("no text found in the PDF (a scanned PDF has none to read)")
    return pages


def chunks(pages: list[str]) -> list[tuple[int, str]]:
    """(page number, passage) pairs of about CHUNK_CHARS, cut at sentence ends."""
    out: list[tuple[int, str]] = []
    for no, text in enumerate(pages, start=1):
        buf = ""
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if buf and len(buf) + len(sentence) > CHUNK_CHARS:
                out.append((no, buf))
                buf = ""
            buf = f"{buf} {sentence}".strip()
        if buf:
            out.append((no, buf))
    return out


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def select_passages(
    question: str,
    pages: list[str],
    embed: Callable[[list[str]], np.ndarray] | None = None,
    k: int = 4,
) -> list[tuple[int, str]]:
    """The k passages that bear most on the question, in document order."""
    parts = chunks(pages)
    if len(parts) <= k:
        return parts
    q = _words(question)
    overlap = [len(q & _words(t)) for _, t in parts]
    keep = sorted(range(len(parts)), key=lambda i: (-overlap[i], i))[:24]
    if embed is not None:
        vecs = np.asarray(embed([question] + [parts[i][1] for i in keep]), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        sims = vecs[1:] @ vecs[0]
        keep = [keep[i] for i in np.argsort(-sims)]
    return [parts[i] for i in sorted(keep[:k])]
