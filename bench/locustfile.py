"""Load test: locust -f bench/locustfile.py --host https://YOUR-APP.onrender.com -u 20 -r 5 -t 2m
Set TOKENWISE_KEY in the environment. Uses workload prompts, so the cache warms up as it runs.
Watch your daily budget: misses cost real tokens."""
import json
import os
import random

from locust import HttpUser, between, task

PROMPTS = [json.loads(l)["prompt"] for l in open(os.getenv("WORKLOAD", "bench/workload.jsonl"))]


class GatewayUser(HttpUser):
    wait_time = between(0.5, 2)

    @task
    def chat(self):
        self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['TOKENWISE_KEY']}"},
            json={"model": "auto", "temperature": 0, "max_tokens": 200,
                  "messages": [{"role": "user", "content": random.choice(PROMPTS)}]},
            name="/v1/chat/completions",
        )
