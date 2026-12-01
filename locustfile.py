"""Load test: p95 latency at a fixed number of concurrent users.

    uv run locust -f locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 2m

Queries rotate so the response cache does not hide model latency; set CACHE=1 to measure
the cached path instead.
"""

import itertools
import os
import random

from locust import HttpUser, between, task

QUERIES = [
    "What is the capital of Canada?",
    "Who wrote Pride and Prejudice?",
    "A shop sells 14 pens at $3 each and 6 notebooks at $5 each. What is the total?",
    "What is the boiling point of water in Fahrenheit?",
    "According to the passage, what did the Normans adopt?",
    "Which planet has the most moons?",
]
_n = itertools.count()


class Asker(HttpUser):
    wait_time = between(0.5, 2)

    @task
    def ask(self):
        q = random.choice(QUERIES)
        if not os.getenv("CACHE"):
            q = f"{q} (#{next(_n)})"
        with self.client.post(
            "/v1/answer", json={"query": q}, catch_response=True, name="/v1/answer"
        ) as r:
            if r.status_code == 429:
                r.success()  # the token bucket doing its job, not an error
