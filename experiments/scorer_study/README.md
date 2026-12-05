# Scorer and model study

The write-up is [docs/scorer-and-models.md](../../docs/scorer-and-models.md). Nothing here calls a
model: it reads `data/oracle.jsonl` and the policy study's arrays (run
`experiments/policy_study/build.py` first). Run from the repository root:

```powershell
$env:PYTHONPATH = "experiments/policy_study;experiments/scorer_study"
uv run --extra eval python experiments/scorer_study/flips.py experiments/scorer_study/flipped.json   # what the fair scorer changes, per rule
uv run --extra eval python experiments/scorer_study/rescore.py           # study arrays re-scored; headline numbers both ways
uv run --extra eval python experiments/scorer_study/fairrouter.py        # router retrained on fair labels (~5 min)
uv run --extra eval python experiments/scorer_study/residual.py experiments/scorer_study/residual.json   # answers still marked wrong
uv run --extra eval python experiments/scorer_study/labels_from_reading.py experiments/scorer_study    # rebuilds labels.json
uv run --extra eval python experiments/scorer_study/mathroute.py         # small vs calculator route on maths
uv run --extra eval python experiments/scorer_study/reprice.py           # costs at DeepInfra prices
uv run --extra eval python experiments/scorer_study/newprices.py         # what the old budget buys at new prices
uv run --extra eval python experiments/scorer_study/pilotcost.py         # cost estimates for the paid pilots
```

| File | What it is |
| --- | --- |
| `fair.py` | The fair scorer: the strict scorer plus normalisation rules, each switchable. |
| `labels.json` | My reading of 310 answers: the 100 the fair scorer flips, and every answer it still marks wrong for router v2 and the fixed pipeline. `yes` = right in meaning, `part` = arguable, `no` = wrong. |
| `labels_from_reading.py` | How `labels.json` was written: the readings as index lists over `flipped.json` and `residual.json`. |

Prices in `reprice.py`, `newprices.py` and `pilotcost.py` are OpenRouter's on 5 December 2026.
