"""Confidence after the answer: self-consistency agreement, plus a verifier from a different
model family only in the borderline band. The combined raw score is calibrated with
isotonic regression fitted on validation data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from neuroroute.config import ConfidenceConfig
from neuroroute.providers.gateway import AllProvidersFailed, Gateway
from neuroroute.routes import Attempt
from neuroroute.trace import Trace

VERIFY_SYSTEM = (
    "You check answers. Given a question, optional context and a proposed short answer, "
    "estimate the probability that the proposed answer is correct. Reply with only a number "
    "between 0 and 1."
)
_FLOAT = re.compile(r"\d*\.\d+|\d+")


class Calibrator:
    """Maps a raw score to P(correct). Identity until fitted."""

    def __init__(self, model=None):
        self.model = model  # sklearn IsotonicRegression

    @property
    def fitted(self) -> bool:
        return self.model is not None

    def __call__(self, raw: float) -> float:
        if self.model is None:
            return float(raw)
        return float(self.model.predict(np.array([raw]))[0])

    def fit(self, raw: np.ndarray, correct: np.ndarray) -> Calibrator:
        from sklearn.isotonic import IsotonicRegression

        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw, correct
        )
        return self

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @staticmethod
    def load(path: Path | str) -> Calibrator:
        p = Path(path)
        return Calibrator(joblib.load(p) if p.exists() else None)


def raw_score(
    cfg: ConfidenceConfig, agreement: float | None, verifier: float | None, router_p: float | None
) -> float:
    """Weighted mean of the signals that exist for this attempt."""
    parts = [
        (agreement, cfg.weights.get("agreement", 0.5)),
        (verifier, cfg.weights.get("verifier", 0.35)),
        (router_p, cfg.weights.get("router", 0.15)),
    ]
    num = sum(v * w for v, w in parts if v is not None)
    den = sum(w for v, w in parts if v is not None)
    return num / den if den else 0.5


def parse_probability(text: str) -> float | None:
    """The last number in [0, 1] in the verifier's reply."""
    vals = [float(x) for x in _FLOAT.findall(text or "")]
    vals = [v for v in vals if 0.0 <= v <= 1.0]
    return vals[-1] if vals else None


@dataclass
class Confidence:
    raw: float
    calibrated: float
    agreement: float | None
    verifier: float | None
    router_p: float | None


class ConfidenceScorer:
    def __init__(self, cfg: ConfidenceConfig, gateway: Gateway, calibrator: Calibrator):
        self.cfg = cfg
        self.gw = gateway
        self.calibrator = calibrator

    def needs_verifier(self, pre: float) -> bool:
        lo, hi = self.cfg.borderline
        return lo <= pre <= hi

    async def verify(self, query: str, attempt: Attempt, trace: Trace) -> float | None:
        ctx = "\n".join(s.get("text", "") for s in attempt.sources[:3])
        content = f"Question: {query}\n"
        if ctx:
            content += f"Context:\n{ctx}\n"
        content += f"Proposed answer: {attempt.answer}\nProbability correct:"
        try:
            c = await self.gw.complete(
                "verifier",
                [{"role": "user", "content": content}],
                system=VERIFY_SYSTEM,
                trace=trace,
                kind="verify",
                name="verifier",
                rung=attempt.rung,
            )
        except AllProvidersFailed:
            return None
        return parse_probability(c.text)

    async def score(
        self, query: str, attempt: Attempt, router_p: float | None, trace: Trace
    ) -> Confidence:
        pre = raw_score(self.cfg, attempt.agreement, None, router_p)
        verifier = None
        if self.needs_verifier(pre):
            verifier = await self.verify(query, attempt, trace)
        raw = raw_score(self.cfg, attempt.agreement, verifier, router_p)
        return Confidence(raw, self.calibrator(raw), attempt.agreement, verifier, router_p)
