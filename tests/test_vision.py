"""Vision route: an attached image is read by the vision model, never by a text route."""

import pytest

from neuroroute.cache import MemoryCache
from neuroroute.engine import BadRequest
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import AllProvidersFailed
from neuroroute.tools.vision import image_digest, image_media_type, vision_message
from tests.conftest import make_engine

PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


@pytest.mark.parametrize(
    ("head", "kind"),
    [
        (PNG, "image/png"),
        (b"\xff\xd8\xff\xe0" + bytes(16), "image/jpeg"),
        (b"GIF89a" + bytes(16), "image/gif"),
        (b"RIFF\x10\x00\x00\x00WEBPVP8 " + bytes(16), "image/webp"),
        (b"%PDF-1.7", None),
        (b"<svg xmlns='http://www.w3.org/2000/svg'/>", None),
        (b"", None),
    ],
)
def test_image_type_comes_from_the_bytes(head, kind):
    assert image_media_type(head) == kind


def test_vision_message_carries_the_question_and_the_image():
    msg = vision_message("What is shown?", PNG, "image/png")
    text, image = msg["content"]
    assert text == {"type": "text", "text": "What is shown?"}
    assert image["image_url"]["url"].startswith("data:image/png;base64,iVBORw0KGgo")
    assert image_digest(PNG) != image_digest(PNG + b"x")


async def test_an_image_goes_to_the_vision_route(cfg, gateway, providers):
    providers["openrouter"].script = lambda m, msgs, s, t: "The third bar is tallest.\nAnswer: Q3"
    res = await make_engine(cfg, gateway).answer(
        "Which quarter was highest?", "auto", image=PNG, image_type="image/png"
    )
    assert (res.route, res.final_route, res.complexity, res.plan) == (
        "vision",
        "vision",
        "vision",
        ["vision"],
    )
    assert res.answer == "Q3" and res.confidence is None and not res.low_confidence
    assert res.used_large and res.router_probs is None
    call = providers["openrouter"].calls[-1]
    assert call["model"] == cfg.models.models["vision"].id
    parts = call["messages"][0]["content"]
    assert parts[0]["text"] == "Which quarter was highest?"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert not providers["groq"].calls  # no text route ran
    decision = res.steps[0]
    assert decision["detail"]["reason"] == "an image is attached, so vision processing is required"
    conf = [s for s in res.steps if s["kind"] == "confidence"]
    assert conf[0]["detail"]["answer_check"] == "ok"
    assert res.cost_usd > 0


async def test_an_image_without_a_question_is_described(cfg, gateway):
    res = await make_engine(cfg, gateway).answer(None, "auto", image=PNG, image_type="image/png")
    assert res.query == "Describe this image." and res.route == "vision"


async def test_a_non_answer_about_an_image_is_flagged(cfg, gateway, providers):
    providers["openrouter"].script = lambda m, msgs, s, t: "Answer: Unknown"
    res = await make_engine(cfg, gateway).answer(
        "Who is this?", "auto", image=PNG, image_type="image/png"
    )
    assert res.low_confidence and "answer check failed" in res.reason


async def test_image_answers_are_cached_per_image(cfg, gateway):
    eng = make_engine(cfg, gateway, cache=MemoryCache())
    first = await eng.answer("What is this?", "auto", image=PNG, image_type="image/png")
    again = await eng.answer("What is this?", "auto", image=PNG, image_type="image/png")
    other = await eng.answer("What is this?", "auto", image=PNG + b"x", image_type="image/png")
    text = await eng.answer("What is this?", "auto")
    assert not first.cached and again.cached and not other.cached and not text.cached
    assert again.route == "vision" and again.cost_usd == 0


async def test_images_need_auto_mode_and_no_recording(cfg, gateway):
    eng = make_engine(cfg, gateway)
    with pytest.raises(BadRequest, match="auto mode"):
        await eng.answer("q", "fixed", image=PNG, image_type="image/png")
    with pytest.raises(BadRequest, match="not both"):
        await eng.answer(None, "auto", audio=b"x", image=PNG, image_type="image/png")
    with pytest.raises(BadRequest, match="unsupported image"):
        await eng.answer("q", "auto", image=b"not an image", image_type=None)


async def test_vision_never_falls_back_to_a_text_model(cfg, gateway, providers):
    providers["openrouter"].fail_with = ProviderError(
        "down", provider="openrouter", retryable=False
    )
    providers["openrouter"].fail_times = -1
    with pytest.raises(AllProvidersFailed):
        await make_engine(cfg, gateway).answer("q", "auto", image=PNG, image_type="image/png")
    assert not providers["groq"].calls  # a text model cannot read the image


# -- the HTTP contract ---------------------------------------------------------------------


def test_an_image_upload_is_answered_by_the_vision_route(api):
    r = api.post(
        "/v1/answer",
        files={"image": ("chart.png", PNG, "image/png")},
        data={"query": "Which quarter was highest?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "vision" and body["complexity"] == "vision"
    trace = api.get(f"/v1/traces/{body['trace_id']}").json()
    assert trace["input_kind"] == "image"


@pytest.mark.parametrize(
    ("blob", "code"),
    [
        (b"just text pretending to be a picture", 415),
        (b"%PDF-1.7 fake", 415),
        (PNG + bytes(5 * 1024 * 1024), 413),
    ],
)
def test_bad_images_are_refused_before_any_model(api, providers, blob, code):
    r = api.post("/v1/answer", files={"image": ("x.png", blob, "image/png")})
    assert r.status_code == code
    assert not providers["openrouter"].calls and not providers["groq"].calls


def test_image_with_audio_or_a_forced_mode_is_400(api):
    both = api.post(
        "/v1/answer",
        files={"image": ("x.png", PNG, "image/png"), "audio": ("q.webm", b"abc", "audio/webm")},
    )
    assert both.status_code == 400
    forced = api.post(
        "/v1/answer", files={"image": ("x.png", PNG, "image/png")}, data={"mode": "fixed"}
    )
    assert forced.status_code == 400 and "auto mode" in forced.json()["detail"]
