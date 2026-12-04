"""Image input: format checks and the request the vision model receives.

The learned router was trained on text questions, so it cannot score an image. Whether vision
processing is required is decided by the input itself: an attached image goes to the vision
route, a model that reads images (Claude Haiku 5.5 through OpenRouter).
"""

from __future__ import annotations

import base64
import hashlib

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # the per-image limit of the model API
DEFAULT_QUESTION = "Describe this image."

SYSTEM_VISION = (
    "You answer questions about the attached image. Look carefully and reason briefly, then end "
    "with one line in the form 'Answer: <answer>'. Keep the answer to a few words, a number, or "
    "at most two sentences for a description."
)


def image_media_type(data: bytes) -> str | None:
    """The image type from the file's first bytes, not from its name or the client's claim."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_digest(data: bytes) -> str:
    """Short content hash: the cache key for an image plus its question."""
    return hashlib.sha256(data).hexdigest()[:32]


def vision_message(question: str, data: bytes, media_type: str) -> dict:
    """One user message with the question and the image, in the OpenAI-compatible format
    OpenRouter accepts."""
    url = f"data:{media_type};base64,{base64.b64encode(data).decode()}"
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }
