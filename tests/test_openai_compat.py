"""OpenAI compatibility, checked with the real OpenAI Python SDK against the app (fake model
providers, so nothing here costs money)."""

import base64
import json

import pytest

openai = pytest.importorskip("openai")

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64  # the magic bytes are what the API checks


@pytest.fixture
def client(api):
    # The test client is an httpx.Client bound to the app: the SDK sends its requests there.
    return openai.OpenAI(
        base_url="http://testserver/v1", api_key="unused", http_client=api, max_retries=0
    )


def test_chat_completion_through_the_sdk(client, api):
    reply = client.chat.completions.create(
        model="neuroroute",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        temperature=0.2,  # accepted and ignored: the router picks the models
    )
    assert reply.choices[0].message.content == "42"
    assert reply.choices[0].finish_reason == "stop" and reply.model == "neuroroute"
    assert reply.usage.total_tokens > 0
    nr = reply.model_extra["neuroroute"]
    assert nr["route"] == "small" and nr["profile"] == "fast" and nr["cost_usd"] > 0
    assert reply.id == f"chatcmpl-{nr['trace_id']}"
    # The same trace the dashboard shows.
    assert api.get(f"/v1/traces/{nr['trace_id']}").json()["answer"] == "42"


def test_streaming_sends_the_checked_answer_as_events(client):
    stream = client.chat.completions.create(
        model="neuroroute",
        messages=[{"role": "user", "content": "What is the capital of Italy?"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "42"
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "stop"
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens > 0
    assert any("neuroroute" in (c.model_extra or {}) for c in chunks)


def test_models_list_the_serving_profiles(client):
    ids = [m.id for m in client.models.list()]
    assert ids == ["neuroroute", "neuroroute-fast", "neuroroute-economy"]


@pytest.mark.parametrize(
    ("model", "reported", "profile"),
    [
        ("neuroroute-economy", "neuroroute-economy", "economy"),
        ("neuroroute-fast", "neuroroute-fast", "fast"),
        ("gpt-4o", "neuroroute", "fast"),  # a hard-coded name still works
    ],
)
def test_model_name_picks_the_serving_profile(client, model, reported, profile):
    reply = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": f"Question for {model}?"}]
    )
    assert reply.model == reported and reply.model_extra["neuroroute"]["profile"] == profile


def test_an_image_as_a_data_url_goes_to_the_vision_route(client):
    url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    reply = client.chat.completions.create(
        model="neuroroute",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
    )
    assert reply.model_extra["neuroroute"]["route"] == "vision"


def test_a_recording_is_transcribed_then_answered(client):
    audio = base64.b64encode(b"RIFF fake wav").decode()
    reply = client.chat.completions.create(
        model="neuroroute",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}
                ],
            }
        ],
    )
    assert reply.model_extra["neuroroute"]["transcript"] == "what is the capital of france"


def test_earlier_turns_are_reported_as_not_used(client):
    reply = client.chat.completions.create(
        model="neuroroute",
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "What is the capital of Spain?"},
        ],
    )
    assert "earlier turns were not used" in reply.model_extra["neuroroute"]["note"]


@pytest.mark.parametrize(
    ("body", "status", "words"),
    [
        ({"messages": []}, 400, "non-empty"),
        ({"messages": [{"role": "system", "content": "x"}]}, 400, "role 'user'"),
        ({"messages": [{"role": "user", "content": "hi"}], "n": 2}, 400, "n must be 1"),
        (
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f"}}],
            },
            400,
            "tool calling",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "http://169.254.169.254/x"}}
                        ],
                    }
                ]
            },
            400,
            "data URL",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,bm90IGFuIGltYWdl"},
                            }
                        ],
                    }
                ]
            },
            415,
            "unsupported image",
        ),
        ({"messages": [{"role": "user", "content": "x" * 4001}]}, 400, "longer than"),
    ],
)
def test_bad_requests_get_openai_style_errors_before_any_model_call(api, body, status, words):
    before = sum(len(p.calls) for p in api.providers.values())
    r = api.post("/v1/chat/completions", json={"model": "neuroroute", **body})
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert words in err["message"] and err["type"] == "invalid_request_error"
    assert sum(len(p.calls) for p in api.providers.values()) == before


def test_sdk_raises_its_own_error_types(client):
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="neuroroute", messages=[])


def test_invalid_json_is_an_openai_error(api):
    r = api.post(
        "/v1/chat/completions", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert r.status_code == 400 and "valid JSON" in r.json()["error"]["message"]
    assert json.loads(r.text)["error"]["type"] == "invalid_request_error"


def test_rate_limit_is_a_429_the_sdk_understands(client, api):
    from neuroroute.budget import MemoryTokenBucket

    api.app.state.c.engine.bucket = MemoryTokenBucket(1, 0.0001)
    client.chat.completions.create(model="neuroroute", messages=[{"role": "user", "content": "a?"}])
    with pytest.raises(openai.RateLimitError):
        client.chat.completions.create(
            model="neuroroute", messages=[{"role": "user", "content": "b?"}]
        )
