"""Feedback: a wrong answer leaves the cache at once, and verdicts on routed answers become
router labels; only the asker (or the operator) can judge an answer."""

import pytest


@pytest.fixture
def admin(monkeypatch):
    from pydantic import SecretStr

    import neuroroute.api.app as app_module

    base = app_module.get_settings()
    monkeypatch.setattr(
        app_module,
        "get_settings",
        lambda: base.model_copy(update={"admin_token": SecretStr("op-secret-123")}),
    )
    return {"x-admin-token": "op-secret-123"}


def ask(api, q):
    r = api.post("/v1/answer", json={"query": q})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_wrong_answer_leaves_the_cache_and_is_answered_again(api):
    first = ask(api, "What is the capital of France?")
    assert ask(api, "What is the capital of France?")["cached"]  # cached before the verdict

    r = api.post("/v1/feedback", json={"trace_id": first["trace_id"], "correct": False})
    assert r.status_code == 200, r.text
    assert r.json() == {
        "trace_id": first["trace_id"],
        "correct": False,
        "evicted": True,
        "router_label": True,  # routed by the router, answered on its route
    }
    again = ask(api, "What is the capital of France?")
    assert not again["cached"]  # answered afresh


def test_a_right_answer_stays_cached_and_the_verdict_shows_on_the_trace(api):
    a = ask(api, "Who wrote Hamlet?")
    r = api.post(
        "/v1/feedback", json={"trace_id": a["trace_id"], "correct": True, "comment": "spot on"}
    )
    assert r.json()["evicted"] is False
    assert ask(api, "Who wrote Hamlet?")["cached"]
    t = api.get(f"/v1/traces/{a['trace_id']}").json()
    assert t["feedback"] == {"correct": True, "comment": "spot on"}
    # A new verdict replaces the old one.
    api.post("/v1/feedback", json={"trace_id": a["trace_id"], "correct": False})
    assert api.get(f"/v1/traces/{a['trace_id']}").json()["feedback"]["correct"] is False


def test_a_cached_answer_gives_no_router_label(api):
    ask(api, "Who painted the Mona Lisa?")
    hit = ask(api, "Who painted the Mona Lisa?")
    r = api.post("/v1/feedback", json={"trace_id": hit["trace_id"], "correct": True})
    assert r.json()["router_label"] is False  # the cache answered, not a route


def test_only_the_asker_can_judge_an_answer(api, admin):
    a = ask(api, "What is the capital of Peru?")
    api.cookies.clear()  # another visitor
    r = api.post("/v1/feedback", json={"trace_id": a["trace_id"], "correct": False})
    assert r.status_code == 404
    r = api.post("/v1/feedback", json={"trace_id": a["trace_id"], "correct": False}, headers=admin)
    assert r.status_code == 200
    assert api.post("/v1/feedback", json={"trace_id": "nope", "correct": True}).status_code == 404
    assert api.post("/v1/feedback", json={"correct": True}).status_code == 422


def test_metrics_count_verdicts_and_the_operator_can_export_them(api, admin):
    a, b = ask(api, "What is the capital of Chile?"), ask(api, "What is the capital of Cuba?")
    api.post("/v1/feedback", json={"trace_id": a["trace_id"], "correct": True})
    api.post("/v1/feedback", json={"trace_id": b["trace_id"], "correct": False})
    assert api.get("/v1/metrics").json()["feedback"] == {"right": 1, "wrong": 1}

    assert api.get("/v1/feedback").status_code == 403  # other visitors' questions
    rows = api.get("/v1/feedback", headers=admin).json()
    assert {r["trace_id"] for r in rows} == {a["trace_id"], b["trace_id"]}
    label = next(r for r in rows if r["trace_id"] == b["trace_id"])["router_label"]
    assert label["route"] == "small" and label["correct"] is False


def test_clearing_my_cache_drops_only_my_questions(api):
    ask(api, "What is the capital of France?")
    assert ask(api, "What is the capital of France?")["cached"]
    mine = api.cookies.get("nr_session")
    api.cookies.clear()  # another visitor asks something else
    ask(api, "What is the capital of Spain?")
    other = api.cookies.get("nr_session")
    api.cookies.clear()
    api.cookies.set("nr_session", mine)

    r = api.post("/v1/cache/clear")
    assert r.status_code == 200 and r.json() == {"questions": 1, "cleared": 1}
    assert not ask(api, "What is the capital of France?")["cached"]  # routed afresh
    api.cookies.clear()
    api.cookies.set("nr_session", other)
    assert ask(api, "What is the capital of Spain?")["cached"]  # the other visitor's stays


def test_clearing_my_traces_deletes_only_mine(api):
    ask(api, "What is the capital of France?")
    mine = api.cookies.get("nr_session")
    api.cookies.clear()
    ask(api, "What is the capital of Spain?")
    other = api.cookies.get("nr_session")
    api.cookies.clear()
    api.cookies.set("nr_session", mine)

    r = api.delete("/v1/traces")
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    assert api.get("/v1/traces").json() == []
    api.cookies.clear()
    api.cookies.set("nr_session", other)
    assert len(api.get("/v1/traces").json()) == 1  # the other visitor's is untouched
