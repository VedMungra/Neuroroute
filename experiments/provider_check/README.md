# Provider check: the same models on DeepInfra instead of Groq

Run on 6 December 2026, with approval, for $0.0465 of OpenRouter credit. The write-up is in
[docs/scorer-and-models.md](../../docs/scorer-and-models.md), section 2.

```powershell
uv run --extra eval python experiments/provider_check/run.py          # spends credit; resumable
$env:PYTHONPATH = "experiments/policy_study;experiments/scorer_study"
uv run --extra eval python experiments/provider_check/compare.py      # no model calls
```

| File | What it is |
| --- | --- |
| `run.py` | gpt-oss-20b and gpt-oss-120b pinned to OpenRouter's `deepinfra/bf16` endpoint, no fallback, no replay cache; the 150 held-out questions (test2) through every route except web search. Records which provider served each call. |
| `deepinfra_test2.jsonl` | The 750 answers, in the oracle's row format. DeepInfra served all 1,628 calls; no errors. |
| `compare.py` | Against the stored Groq answers on the same questions: accuracy with both scorers, paired McNemar test, billed cost, latency; router v2 and the fixed pipeline with each provider. |
