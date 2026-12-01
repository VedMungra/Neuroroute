"""Adapters against mocked HTTP (respx): token accounting, cost, error mapping."""

import httpx
import pytest
import respx

from neuroroute.providers.anthropic_provider import AnthropicProvider
from neuroroute.providers.base import ProviderError
from neuroroute.providers.groq_provider import GroqProvider


@respx.mock
async def test_groq_completion_and_cost(cfg):
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Answer: Paris"},
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300},
            },
        )
    )
    p = GroqProvider("test-key")
    c = await p.complete(
        cfg.models.models["small"], [{"role": "user", "content": "q"}], system="s", temperature=0
    )
    assert c.text == "Answer: Paris"
    assert c.cost_usd == pytest.approx((1000 * 0.075 + 300 * 0.30) / 1e6)
    sent = respx.calls.last.request
    assert b'"reasoning_effort":"low"' in sent.content.replace(b" ", b"")


@respx.mock
async def test_groq_rate_limit_is_retryable(cfg):
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )
    with pytest.raises(ProviderError) as e:
        await GroqProvider("k").complete(
            cfg.models.models["small"], [{"role": "user", "content": "q"}]
        )
    assert e.value.retryable and e.value.status == 429


def _anthropic(status: int, body: dict, seen: list) -> AnthropicProvider:
    """The Anthropic SDK 2.x uses httpx2, which respx does not patch: mock its transport."""
    import anthropic
    import httpx2

    def handler(request):
        seen.append(request)
        return httpx2.Response(status, json=body)

    client = anthropic.AsyncAnthropic(
        api_key="k",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicProvider("k", client=client)


async def test_anthropic_completion_and_effort(cfg):
    seen: list = []
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": "0.9"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 500, "output_tokens": 40},
    }
    c = await _anthropic(200, body, seen).complete(
        cfg.models.models["verifier"], [{"role": "user", "content": "q"}], system="s"
    )
    assert c.text == "0.9"
    assert c.cost_usd == pytest.approx((500 * 0.10 + 40 * 0.50) / 1e6)
    sent = seen[-1].content
    assert str(seen[-1].url) == "https://api.anthropic.com/v1/messages"
    assert b'"effort":"low"' in sent.replace(b" ", b"")
    assert b"temperature" not in sent


async def test_anthropic_bad_request_not_retryable(cfg):
    err = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    with pytest.raises(ProviderError) as e:
        await _anthropic(400, err, []).complete(
            cfg.models.models["top"], [{"role": "user", "content": "q"}]
        )
    assert not e.value.retryable and e.value.status == 400


OR_URL = "https://openrouter.ai/api/v1/chat/completions"


def _or_ok(text: str, cost: float | None = None) -> dict:
    usage = {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540}
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-1",
        "model": "anthropic/claude-haiku-5.5",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
        "usage": usage,
    }


@respx.mock
async def test_openrouter_completion_effort_and_billed_cost(cfg):
    from neuroroute.providers.openrouter_provider import OpenRouterProvider

    respx.post(OR_URL).mock(return_value=httpx.Response(200, json=_or_ok("0.9", cost=0.00007)))
    c = await OpenRouterProvider("sk-or-test").complete(
        cfg.models.models["verifier"],
        [{"role": "user", "content": "q"}],
        system="s",
        temperature=0.7,
    )
    assert c.text == "0.9" and c.provider == "openrouter"
    assert c.cost_usd == pytest.approx(0.00007)  # OpenRouter's billed cost wins
    req = respx.calls.last.request
    body = req.content.replace(b" ", b"")
    assert req.headers["authorization"] == "Bearer sk-or-test"
    assert b'"reasoning":{"effort":"low"}' in body
    assert b'"model":"anthropic/claude-haiku-5.5"' in body
    assert b"temperature" not in body  # Claude rejects non-default sampling


@respx.mock
async def test_openrouter_cost_falls_back_to_price_table(cfg):
    from neuroroute.providers.openrouter_provider import OpenRouterProvider

    respx.post(OR_URL).mock(return_value=httpx.Response(200, json=_or_ok("Answer: 4")))
    c = await OpenRouterProvider("k").complete(
        cfg.models.models["top"], [{"role": "user", "content": "q"}]
    )
    assert c.cost_usd == pytest.approx((500 * 0.10 + 40 * 0.50) / 1e6)


@respx.mock
@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (502, True), (402, False), (401, False)]
)
async def test_openrouter_error_mapping(cfg, status, retryable):
    from neuroroute.providers.openrouter_provider import OpenRouterProvider

    respx.post(OR_URL).mock(
        return_value=httpx.Response(status, json={"error": {"message": "nope", "code": status}})
    )
    with pytest.raises(ProviderError) as e:
        await OpenRouterProvider("k").complete(
            cfg.models.models["top"], [{"role": "user", "content": "q"}]
        )
    assert e.value.retryable is retryable and e.value.status == status


@respx.mock
async def test_openrouter_upstream_error_in_200_is_retryable(cfg):
    from neuroroute.providers.openrouter_provider import OpenRouterProvider

    respx.post(OR_URL).mock(
        return_value=httpx.Response(200, json={"error": {"message": "upstream timeout"}})
    )
    with pytest.raises(ProviderError) as e:
        await OpenRouterProvider("k").complete(
            cfg.models.models["top"], [{"role": "user", "content": "q"}]
        )
    assert e.value.retryable


async def test_openrouter_without_key_fails_locally(cfg):
    from neuroroute.providers.openrouter_provider import OpenRouterProvider

    with respx.mock(assert_all_called=False) as router:
        route = router.post(OR_URL)
        with pytest.raises(ProviderError, match="OPENROUTER_API_KEY"):
            await OpenRouterProvider("").complete(
                cfg.models.models["top"], [{"role": "user", "content": "q"}]
            )
        assert not route.called


def test_shipped_config_pins_openrouter_models_to_groq():
    """When small/large go through OpenRouter, they must stay on Groq's hardware."""
    from neuroroute.config import load_config

    from .conftest import ROOT

    models = load_config(ROOT / "config").models.models
    for tier in ("small", "large"):
        m = models[tier]
        if m.provider == "openrouter":
            assert m.extra["provider"] == {"order": ["groq"], "allow_fallbacks": False}
            assert m.effort and "reasoning_effort" not in m.extra
