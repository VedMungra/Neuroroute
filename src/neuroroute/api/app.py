"""HTTP API. Stateless: all shared state (budget bucket, cache, breaker) lives in Redis,
so any number of replicas can run behind the proxy."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import secrets
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from neuroroute import __version__
from neuroroute.api.openai_compat import make_router
from neuroroute.api.schemas import (
    MAX_QUERY_CHARS,
    AnswerRequest,
    AnswerResponse,
    FeedbackRequest,
    clean_query,
)
from neuroroute.db.store import TraceStore, trace_profile, trace_to_dict
from neuroroute.engine import BadRequest, RateLimited
from neuroroute.feedback import router_label
from neuroroute.logs import configure_logging, log
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import AllProvidersFailed
from neuroroute.settings import get_settings
from neuroroute.tools.pdf import MAX_PDF_BYTES, is_pdf
from neuroroute.tools.vision import MAX_IMAGE_BYTES, image_media_type
from neuroroute.wiring import Components, build

MAX_AUDIO_BYTES = 15 * 1024 * 1024


def create_app(components: Components | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        app.state.c = components or await build(settings)
        log.info("startup", router=app.state.c.router_kind, calibrated=app.state.c.calibrated)
        # Load the embedding model now, in the background, so the first retrieval or
        # learned-router request does not pay for it (or for its first download).
        warm = None
        if components is None and app.state.c.retriever is not None:
            emb = app.state.c.retriever.embedder
            warm = asyncio.create_task(asyncio.to_thread(lambda: emb._model))
        yield
        if warm is not None and not warm.done():
            warm.cancel()
        if app.state.c.redis is not None:
            await app.state.c.redis.aclose()

    app = FastAPI(title="NeuroRoute", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def session_cookie(request: Request, call_next):
        """An anonymous id per browser (random, HttpOnly, 30 days): it ties traces to the
        visitor who asked, so the Traces page shows only their own questions."""
        sid = request.cookies.get(SESSION_COOKIE, "")
        known = bool(_SESSION_RE.fullmatch(sid))
        request.state.session = sid if known else secrets.token_urlsafe(18)
        response = await call_next(request)
        if not known:
            https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
            response.set_cookie(
                SESSION_COOKIE,
                request.state.session,
                max_age=30 * 86400,
                httponly=True,
                samesite="lax",
                secure=https,
            )
        return response

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        structlog.contextvars.bind_contextvars(request_id=rid)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        response.headers["x-request-id"] = rid
        return response

    def c(request: Request) -> Components:
        return request.app.state.c

    def store(request: Request) -> TraceStore:
        s = c(request).store
        if not isinstance(s, TraceStore):
            raise HTTPException(503, "trace storage is not configured")
        return s

    @app.post("/v1/answer", response_model=AnswerResponse)
    async def answer(request: Request):
        """JSON {query, mode, profile}, or multipart with an `audio` or `image` file and optional
        `query`, `mode`, `profile`."""
        ctype = request.headers.get("content-type", "")
        audio = image = image_type = pdf = accuracy = None
        filename = "audio.webm"
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            try:  # close the upload's temp file even when the request is refused
                (
                    query,
                    mode,
                    profile,
                    audio,
                    filename,
                    image,
                    image_type,
                    pdf,
                    accuracy,
                ) = await _read_form(form, filename)
            finally:
                await form.close()
        else:
            try:
                body = AnswerRequest(**json.loads(await request.body() or b"{}"))
            except Exception as e:
                raise HTTPException(422, f"invalid body: {e}") from e
            query, mode, profile = body.query, body.mode, body.profile
            accuracy = body.accuracy
        try:
            res = await c(request).engine.answer(
                query,
                mode,
                audio=audio,
                filename=filename,
                image=image,
                image_type=image_type,
                pdf=pdf,
                client=_client_id(request),
                session=request.state.session,
                profile=profile,
                accuracy=accuracy,
            )
        except BadRequest as e:
            raise HTTPException(400, str(e)) from e
        except RateLimited as e:
            raise HTTPException(429, str(e)) from e
        except AllProvidersFailed as e:
            raise HTTPException(503, "every model provider is unavailable") from e
        except ProviderError as e:  # transcription, which has no fallback provider
            # The provider's own message stays in the logs; the client gets a plain one.
            log.warning("transcription_failed", status=e.status, error=str(e))
            if e.status is not None and 400 <= e.status < 500 and e.status != 429:
                raise HTTPException(422, "the audio could not be transcribed") from e
            raise HTTPException(503, "transcription is unavailable; type the question") from e
        return res.to_dict()

    @app.get("/v1/traces")
    async def traces(request: Request, limit: int = 50):
        """This browser's own requests, newest first (every visitor's with the admin token)."""
        who = None if _is_admin(request) else request.state.session
        rows = await store(request).recent(min(max(limit, 1), 500), session_id=who)
        return [trace_to_dict(r, with_steps=False) for r in rows]

    @app.post("/v1/transcribe")
    async def transcribe(request: Request):
        """Multipart `audio`: the spoken question as text, for the question box. Nothing is
        answered; the asker edits the text and presses Ask."""
        if not request.headers.get("content-type", "").startswith("multipart/form-data"):
            raise HTTPException(415, "send the recording as multipart/form-data with `audio`")
        form = await request.form()
        try:
            f = form.get("audio")
            if f is None or not hasattr(f, "read"):
                raise HTTPException(422, "send the recording as `audio`")
            if (getattr(f, "size", None) or 0) > MAX_AUDIO_BYTES:
                raise HTTPException(413, "audio file is larger than 15 MB")
            filename = _audio_filename(f.filename or "", getattr(f, "content_type", None))
            audio = await f.read()
        finally:
            await form.close()
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "audio file is larger than 15 MB")
        try:
            text = await c(request).engine.transcribe(audio, filename, _client_id(request))
        except BadRequest as e:
            raise HTTPException(400, str(e)) from e
        except RateLimited as e:
            raise HTTPException(429, str(e)) from e
        except ProviderError as e:
            log.warning("transcription_failed", status=e.status, error=str(e))
            raise HTTPException(503, "transcription is unavailable; type the question") from e
        return {"text": text}

    @app.delete("/v1/traces")
    async def clear_my_traces(request: Request):
        """Delete this browser's own traces (the Traces page starts empty again). Never
        another visitor's: the session cookie decides."""
        return {"deleted": await store(request).delete_session(request.state.session)}

    @app.get("/v1/traces/{trace_id}")
    async def trace(request: Request, trace_id: str):
        row = await store(request).get(trace_id)
        # Another visitor's trace looks the same as a missing one.
        if row is None or (row.session_id != request.state.session and not _is_admin(request)):
            raise HTTPException(404, "trace not found")
        return trace_to_dict(row)

    @app.post("/v1/feedback")
    async def feedback(request: Request):
        """The asker marks one of their answers right or wrong. A wrong one is dropped from
        the cache at once; a verdict on a routed text answer is a label for retraining."""
        try:
            body = FeedbackRequest(**json.loads(await request.body() or b"{}"))
        except Exception as e:
            raise HTTPException(422, f"invalid body: {e}") from e
        st = store(request)
        row = await st.get(body.trace_id)
        if row is None or (row.session_id != request.state.session and not _is_admin(request)):
            raise HTTPException(404, "trace not found")
        if row.status != "ok" or not row.answer:
            raise HTTPException(400, "this request has no answer to judge")
        await st.save_feedback(row.id, body.correct, body.comment)
        evicted = False
        if not body.correct and row.input_kind != "image":
            evicted = await c(request).engine.forget(row.query, row.mode, trace_profile(row))
        row = await st.get(row.id)
        label = router_label(row, c(request).cfg.route_names)
        return {
            "trace_id": row.id,
            "correct": body.correct,
            "evicted": evicted,
            "router_label": label is not None,
        }

    @app.post("/v1/cache/clear")
    async def clear_my_cache(request: Request):
        """Drop the cached answers to the questions this browser asked, so asking them again
        routes and answers afresh. Only this visitor's own questions: one visitor cannot
        empty the cache for everyone. Image and PDF answers are keyed by the file's hash,
        which traces do not keep, so they stay."""
        rows = await store(request).recent(500, session_id=request.state.session)
        seen: set[tuple[str, str, str]] = set()
        cleared = 0
        for row in rows:
            key = (row.query, row.mode, trace_profile(row))
            if row.input_kind in ("image", "pdf") or not row.query or key in seen:
                continue
            seen.add(key)
            cleared += int(await c(request).engine.forget(*key))
        return {"questions": len(seen), "cleared": cleared}

    @app.get("/v1/feedback")
    async def feedback_export(request: Request, limit: int = 1000):
        """Every verdict with its question and route, for retraining (admin only: it holds
        other visitors' questions)."""
        if not _is_admin(request):
            raise HTTPException(403, "the admin token is required")
        rows = await store(request).labelled(min(max(limit, 1), 10000))
        routes = c(request).cfg.route_names
        out = []
        for r in rows:
            out.append(
                {
                    "trace_id": r.id,
                    "query": r.query,
                    "mode": r.mode,
                    "route": r.route,
                    "final_route": r.final_route,
                    "cached": r.cached,
                    "input_kind": r.input_kind,
                    "profile": trace_profile(r),
                    "correct": r.feedback.correct,
                    "comment": r.feedback.comment,
                    "created_at": r.feedback.created_at.isoformat(),
                    "router_label": router_label(r, routes),
                }
            )
        return out

    @app.get("/v1/metrics")
    async def metrics(request: Request):
        m = await store(request).metrics(baseline_usd=c(request).engine.baselines())
        bench = _load_benchmark(settings.results_path)
        if bench:
            m["benchmark_headline"] = bench.get("headline")
        live = _load_benchmark(settings.results_path.with_name(LIVE_ROUTER))
        if live:
            m["router_headline"] = live.get("headline")
        more = _load_benchmark(settings.results_path.with_name(THOUSAND))
        if more:  # the largest test (experiments/thousand) is the headline when it exists
            a = more["all"]
            same = ", no clear difference" if a["mcnemar_p"] >= 0.05 else ""
            m["router_headline"] = (
                f"On {a['n']:,} unseen questions, end to end: {a['accuracy']:.1%} accurate against "
                f"{a['fixed_accuracy']:.1%} for the fixed pipeline (McNemar p = "
                f"{a['mcnemar_p']:.2f}{same}) at {a['cost_saving']['saving_pct']:.0f}% "
                "lower model cost."
            )
        return m

    @app.get("/v1/benchmark")
    async def benchmark():
        bench = _load_benchmark(settings.results_path)
        if bench is None:
            raise HTTPException(404, "no benchmark yet: run `neuroroute-eval benchmark`")
        # The first benchmark measured router v1; the router now live has its own result.
        live = _load_benchmark(settings.results_path.with_name(LIVE_ROUTER))
        if live:
            bench = {**bench, "live_router": live}
        # The accuracy dial's measured curve and the same decisions at other prices
        # (experiments/accuracy_dial, experiments/pricing): stored answers, no model calls.
        for key, name in (
            ("accuracy_dial", ACCURACY_DIAL),
            ("pricing", PRICING),
            ("thousand", THOUSAND),
        ):
            extra = _load_benchmark(settings.results_path.with_name(name))
            if extra:
                bench = {**bench, key: extra}
        return bench

    @app.get("/v1/config")
    async def config(request: Request):
        cfg = c(request).cfg
        return {
            "modes": c(request).engine.modes,
            "profiles": c(request).engine.profiles,
            "routes": {k: v.model_dump() for k, v in cfg.routing.routes.items()},
            "tau": c(request).engine.tau,
            "levels": c(request).engine.levels,
            "default_level": cfg.routing.router.default_level,
            "accept": cfg.routing.confidence.accept,
            "router": c(request).router_kind,
            "calibrated": c(request).calibrated,
            "models": {
                k: {"id": v.id, "provider": v.provider} for k, v in cfg.models.models.items()
            },
        }

    # OpenAI-compatible: /v1/chat/completions and /v1/models (api/openai_compat.py).
    app.include_router(make_router(c, _client_id))

    @app.get("/health")
    async def health(request: Request):
        comp = c(request)
        checks = {
            "redis": await _redis_up(comp.redis),
            "database": await comp.store.healthy() if isinstance(comp.store, TraceStore) else False,
            "qdrant": await comp.retriever.healthy() if comp.retriever else False,
            "router": comp.router_kind,
            "calibrated": comp.calibrated,
            "breakers": {name: await b.state() for name, b in comp.gateway.breakers.items()},
        }
        # Without the database, traces and metrics fail: 503. Without Redis, answers still
        # work from in-memory state (resilient.py), so the server is degraded but serving.
        ok = checks["database"]
        redis_ok = comp.redis is None or checks["redis"]
        status = "ok" if ok and redis_ok else "degraded"
        return JSONResponse({"status": status, "checks": checks}, status_code=200 if ok else 503)

    return app


SESSION_COOKIE = "nr_session"
# The live router's held-out result, next to results.json (experiments/router_v3/summary.py).
LIVE_ROUTER = "live-router.json"
ACCURACY_DIAL = "accuracy-dial.json"
PRICING = "pricing.json"
THOUSAND = "thousand.json"
_SESSION_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")


def _is_admin(request: Request) -> bool:
    token = get_settings().admin_token.get_secret_value()
    sent = request.headers.get("x-admin-token", "")
    return bool(token) and hmac.compare_digest(sent.encode(), token.encode())


def _client_id(request: Request) -> str:
    """Who is asking, for per-visitor limits. Behind Caddy the API is not reachable directly,
    and Caddy sets X-Forwarded-For to the address it received the request from (a client's
    own X-Forwarded-For is not trusted), so the last entry is the visitor."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


async def _redis_up(redis) -> bool:
    if redis is None:
        return False
    try:
        return bool(await redis.ping())
    except Exception:
        return False


async def _read_form(
    form, filename: str
) -> tuple[
    str | None, str, str, bytes | None, str, bytes | None, str | None, bytes | None, str | None
]:
    """query, mode, profile, audio bytes and filename, image bytes and type, PDF bytes and the
    accuracy level, from a multipart form, with the same limits as the JSON body."""
    q, mode = form.get("query"), form.get("mode") or "auto"
    profile = form.get("profile") or "fast"
    accuracy = form.get("accuracy") or None
    if not all(isinstance(v, str) for v in (q or "", mode, profile, accuracy or "")):
        raise HTTPException(422, "query, mode, profile and accuracy must be text fields")
    if accuracy is not None and len(accuracy) > 32:
        raise HTTPException(422, "accuracy is too long")
    query = clean_query(q or "") or None
    if query and len(query) > MAX_QUERY_CHARS:
        raise HTTPException(422, f"query is longer than {MAX_QUERY_CHARS} characters")
    audio = None
    f = form.get("audio")
    if f is not None and hasattr(f, "read"):
        if (getattr(f, "size", None) or 0) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "audio file is larger than 15 MB")
        filename = _audio_filename(f.filename or "", getattr(f, "content_type", None))
        audio = await f.read()
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "audio file is larger than 15 MB")
    image = image_type = None
    g = form.get("image")
    if g is not None and hasattr(g, "read"):
        if audio is not None:
            raise HTTPException(400, "send either a recording or an image, not both")
        if (getattr(g, "size", None) or 0) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 5 MB")
        image = await g.read()
        if len(image) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 5 MB")
        image_type = image_media_type(image)  # from the bytes, not the client's claim
        if image_type is None:
            raise HTTPException(415, "unsupported image: send PNG, JPEG, WebP or GIF")
    pdf = None
    d = form.get("pdf")
    if d is not None and hasattr(d, "read"):
        if audio is not None or image is not None:
            raise HTTPException(400, "send one attachment: a recording, an image or a PDF")
        if (getattr(d, "size", None) or 0) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF is larger than 10 MB")
        pdf = await d.read()
        if len(pdf) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF is larger than 10 MB")
        if not is_pdf(pdf):  # from the bytes, not the client's claim
            raise HTTPException(415, "that file is not a PDF")
    return query, mode, profile, audio, filename, image, image_type, pdf, accuracy


# Formats Whisper accepts; it decides by file extension.
AUDIO_EXTS = {"flac", "m4a", "mp3", "mp4", "mpeg", "mpga", "ogg", "opus", "wav", "webm"}
_MIME_EXT = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "video/mp4": "mp4",
}


def _audio_filename(name: str, content_type: str | None) -> str:
    """A neutral file name with an extension Whisper accepts, taken from the upload's name or
    its content type. The client's own file name is never forwarded."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in AUDIO_EXTS:
        ext = _MIME_EXT.get((content_type or "").split(";")[0].strip().lower(), "")
    if not ext:
        raise HTTPException(
            415, "unsupported audio format: send " + ", ".join(sorted(AUDIO_EXTS - {"mpga"}))
        )
    return f"audio.{ext}"


def _load_benchmark(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


app = create_app()
