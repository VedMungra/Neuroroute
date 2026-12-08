"""OpenAI-compatible endpoints, so any OpenAI client can use NeuroRoute by changing its base URL:

    from openai import OpenAI
    client = OpenAI(base_url="https://<host>/v1", api_key="unused")
    r = client.chat.completions.create(model="neuroroute", messages=[...])

POST /v1/chat/completions and GET /v1/models. The model name picks the serving profile:
`neuroroute` and `neuroroute-fast` (Groq), `neuroroute-economy` (DeepInfra, cheaper, slower).
Any other name gets the default, so clients with a hard-coded model keep working. An extra
body field `accuracy` (cheapest, balanced or careful; `extra_body` in the OpenAI SDK) sets the
accuracy dial. NeuroRoute
chooses the models and tools itself, so sampling options (temperature, max_tokens, ...) are
accepted and ignored, and tool calling or n > 1 is refused. It answers one question: the last
user message, with an optional image (a base64 data URL) or recording (input_audio). Streaming
sends the finished answer as server-sent events, because it is only known after the
confidence check. Each response carries a `neuroroute` field: route, cost, confidence,
escalations and the trace id.
"""

from __future__ import annotations

import base64
import binascii
import json
import time
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from neuroroute.api.schemas import MAX_QUERY_CHARS, clean_query
from neuroroute.config import DEFAULT_PROFILE
from neuroroute.engine import BadRequest, RateLimited
from neuroroute.logs import log
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import AllProvidersFailed
from neuroroute.tools.pdf import MAX_PDF_BYTES, is_pdf
from neuroroute.tools.vision import MAX_IMAGE_BYTES, image_media_type

BASE_MODEL = "neuroroute"
MAX_AUDIO_BYTES = 15 * 1024 * 1024
AUDIO_FORMATS = {"wav", "mp3", "m4a", "ogg", "webm", "flac", "mp4", "mpeg", "opus"}
CREATED = 1764633600  # 2 December 2026, when NeuroRoute's models were first served


class OpenAIError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code=None):
        super().__init__(message)
        self.status, self.message, self.type, self.code = status, message, type_, code

    def response(self) -> JSONResponse:
        body = {"message": self.message, "type": self.type, "param": None, "code": self.code}
        return JSONResponse({"error": body}, status_code=self.status)


def model_names(profiles: list[str]) -> list[str]:
    return [BASE_MODEL, *(f"{BASE_MODEL}-{p}" for p in profiles)]


def profile_for(model: str | None, profiles: list[str]) -> tuple[str, str]:
    """(profile, model name to report) for a requested model name."""
    name = (model or "").strip().lower()
    for p in profiles:
        if name == f"{BASE_MODEL}-{p}":
            return p, name
    return DEFAULT_PROFILE, BASE_MODEL


def parse_messages(messages: Any) -> dict[str, Any]:
    """The question to answer: the last user message's text, image and recording."""
    if not isinstance(messages, list) or not messages:
        raise OpenAIError(400, "messages must be a non-empty list")
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        raise OpenAIError(400, "messages need at least one message with role 'user'")
    content = users[-1].get("content")
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    if not isinstance(parts, list):
        raise OpenAIError(400, "message content must be a string or a list of content parts")
    texts: list[str] = []
    image = image_type = audio = pdf = None
    filename = "audio.webm"
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            texts.append(str(part.get("text") or ""))
        elif kind == "image_url":
            if image is not None:
                raise OpenAIError(400, "send one image per request")
            url = part.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            image, image_type = _data_url_image(str(url or ""))
        elif kind == "file":
            if pdf is not None:
                raise OpenAIError(400, "send one file per request")
            pdf = _data_url_pdf(str((part.get("file") or {}).get("file_data") or ""))
        elif kind == "input_audio":
            if audio is not None:
                raise OpenAIError(400, "send one recording per request")
            audio, filename = _audio_part(part.get("input_audio") or {})
        else:
            raise OpenAIError(400, f"unsupported content part type: {kind!r}")
    if sum(x is not None for x in (image, audio, pdf)) > 1:
        raise OpenAIError(400, "send one attachment: a recording, an image or a PDF")
    query = clean_query("\n".join(texts))
    if len(query) > MAX_QUERY_CHARS:
        raise OpenAIError(400, f"the question is longer than {MAX_QUERY_CHARS} characters")
    if not query and image is None and audio is None and pdf is None:
        raise OpenAIError(400, "the last user message is empty")
    turns = sum(
        1 for m in messages if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    )
    return {
        "query": query or None,
        "image": image,
        "image_type": image_type,
        "audio": audio,
        "filename": filename,
        "pdf": pdf,
        "earlier_turns_ignored": turns > 1,
    }


def _data_url_image(url: str) -> tuple[bytes, str]:
    if not url.startswith("data:"):
        # Fetching a URL a caller names would let anyone make the server request it.
        raise OpenAIError(400, "send the image as a base64 data URL (data:image/png;base64,...)")
    header, _, data = url.partition(",")
    if ";base64" not in header:
        raise OpenAIError(400, "the image data URL must be base64-encoded")
    if len(data) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise OpenAIError(413, "image is larger than 5 MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as e:
        raise OpenAIError(400, "the image is not valid base64") from e
    kind = image_media_type(raw)  # from the bytes, not the client's claim
    if kind is None:
        raise OpenAIError(415, "unsupported image: send PNG, JPEG, WebP or GIF")
    return raw, kind


def _data_url_pdf(url: str) -> bytes:
    """A PDF sent as OpenAI's file part: {"type": "file", "file": {"file_data": "data:..."}}."""
    if not url.startswith("data:"):
        raise OpenAIError(
            400, "send the PDF as a base64 data URL (data:application/pdf;base64,...)"
        )
    header, _, data = url.partition(",")
    if ";base64" not in header:
        raise OpenAIError(400, "the PDF data URL must be base64-encoded")
    if len(data) > MAX_PDF_BYTES * 4 // 3 + 4:
        raise OpenAIError(413, "PDF is larger than 10 MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as e:
        raise OpenAIError(400, "the PDF is not valid base64") from e
    if not is_pdf(raw):
        raise OpenAIError(415, "that file is not a PDF")
    return raw


def _audio_part(part: dict) -> tuple[bytes, str]:
    fmt = str(part.get("format") or "").lower()
    if fmt not in AUDIO_FORMATS:
        raise OpenAIError(415, "unsupported audio format: send " + ", ".join(sorted(AUDIO_FORMATS)))
    data = str(part.get("data") or "")
    if len(data) > MAX_AUDIO_BYTES * 4 // 3 + 4:
        raise OpenAIError(413, "audio is larger than 15 MB")
    try:
        return base64.b64decode(data, validate=True), f"audio.{fmt}"
    except (binascii.Error, ValueError) as e:
        raise OpenAIError(400, "the audio is not valid base64") from e


def _usage(steps: list[dict]) -> dict[str, int]:
    tin = sum(int(s.get("tokens_in") or 0) for s in steps)
    tout = sum(int(s.get("tokens_out") or 0) for s in steps)
    return {"prompt_tokens": tin, "completion_tokens": tout, "total_tokens": tin + tout}


def _details(res, earlier_turns_ignored: bool) -> dict[str, Any]:
    d = {
        "trace_id": res.trace_id,
        "route": res.route,
        "final_route": res.final_route,
        "profile": res.profile,
        "accuracy": res.accuracy,
        "cost_usd": res.cost_usd,
        "latency_ms": round(res.latency_ms, 1),
        "confidence": res.confidence,
        "low_confidence": res.low_confidence,
        "escalations": res.escalations,
        "cached": res.cached,
        "reason": res.reason,
        "risk": res.risk,
        "sources": [{"title": s.get("title"), "url": s.get("url")} for s in res.sources],
    }
    if res.transcript:
        d["transcript"] = res.transcript
    if earlier_turns_ignored:
        d["note"] = "NeuroRoute answers one question: earlier turns were not used"
    return d


def make_router(
    components: Callable[[Request], Any], client_id: Callable[[Request], str]
) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/models")
    async def models(request: Request):
        names = model_names(components(request).engine.profiles)
        return {
            "object": "list",
            "data": [
                {"id": n, "object": "model", "created": CREATED, "owned_by": BASE_MODEL}
                for n in names
            ],
        }

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            return await _complete(request)
        except OpenAIError as e:
            return e.response()

    async def _complete(request: Request):
        try:
            body = json.loads(await request.body() or b"{}")
        except json.JSONDecodeError as e:
            raise OpenAIError(400, "the request body is not valid JSON") from e
        if not isinstance(body, dict):
            raise OpenAIError(400, "the request body must be a JSON object")
        if body.get("tools") or body.get("functions"):
            raise OpenAIError(400, "tool calling is not supported: NeuroRoute picks its own tools")
        if body.get("n") not in (None, 1):
            raise OpenAIError(400, "n must be 1")
        engine = components(request).engine
        profile, model = profile_for(body.get("model"), engine.profiles)
        accuracy = body.get("accuracy")
        if accuracy is not None and not isinstance(accuracy, str):
            raise OpenAIError(400, "accuracy must be a string")
        q = parse_messages(body.get("messages"))
        try:
            res = await engine.answer(
                q["query"],
                "auto",
                audio=q["audio"],
                filename=q["filename"],
                image=q["image"],
                image_type=q["image_type"],
                pdf=q["pdf"],
                client=client_id(request),
                session=request.state.session,
                profile=profile,
                accuracy=accuracy,
            )
        except BadRequest as e:
            raise OpenAIError(400, str(e)) from e
        except RateLimited as e:
            raise OpenAIError(429, str(e), "requests", "rate_limit_exceeded") from e
        except AllProvidersFailed as e:
            raise OpenAIError(
                503, "every model provider is unavailable", "server_error", "unavailable"
            ) from e
        except ProviderError as e:  # transcription, which has no fallback provider
            log.warning("transcription_failed", status=e.status, error=str(e))
            if e.status is not None and 400 <= e.status < 500 and e.status != 429:
                raise OpenAIError(422, "the audio could not be transcribed") from e
            raise OpenAIError(503, "transcription is unavailable", "server_error") from e

        cid, created = f"chatcmpl-{res.trace_id}", int(time.time())
        usage, details = _usage(res.steps), _details(res, q["earlier_turns_ignored"])
        if not body.get("stream"):
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res.answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
                "neuroroute": details,
            }

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(choices: list, **extra: Any) -> str:
            data = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": choices,
                **extra,
            }
            return f"data: {json.dumps(data)}\n\n"

        async def events():
            delta = {"role": "assistant", "content": res.answer}
            yield chunk([{"index": 0, "delta": delta, "finish_reason": None}])
            yield chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}], neuroroute=details)
            if include_usage:
                yield chunk([], usage=usage)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
