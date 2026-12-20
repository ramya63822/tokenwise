import asyncio

import pytest

from app.cache import consistent, conversion, exact_key, key_terms, semantic_view
from app.embeddings import HashEmbedder
from app.guardrails import detect_pii
from app.providers import CircuitBreaker
from app.router import Router, extract_features
from app.schemas import ChatMessage, ChatRequest


def req(*msgs, **kw):
    return ChatRequest(messages=[ChatMessage(role=r, content=c) for r, c in msgs], **kw)


@pytest.mark.parametrize("a,b,ok", [
    ("What is the capital of France?", "what is the capital of france", True),
    ("What is the capital of France?", "What is the capital of Japan?", False),
    ("Convert 5 km to miles.", "How many miles is 10 km?", False),
    ("Convert 5 km to miles.", "5 km in miles?", True),
    ("Explain Docker in simple terms.", "ELI5: Docker", True),
])
def test_consistency_guard(a, b, ok):
    assert consistent(a, b)[0] is ok


@pytest.mark.parametrize("text,expected", [
    ("How many miles is 5 km?", ("km", "miles")), ("5 km in miles?", ("km", "miles")),
    ("26.2 mi to kilometres", ("miles", "km")), ("How many km are in a mile?", ("miles", "km")),
    ("150lbs in kgs", ("pounds", "kg")), ("How many pounds is 70 kilograms?", ("kg", "pounds")),
    ("98.6°F in °C", ("fahrenheit", "celsius")), ("What is 21 degrees C in F?", ("celsius", "fahrenheit")),
    ("What is 12 in in cm?", ("inches", "cm")), ("How many inches is 30 cm?", ("cm", "inches")),
    ("30 cm to in", ("cm", "inches")), ("convert miles to km", ("miles", "km")),
    ("Is 5 km longer than 3 miles?", None), ("I ran 5 km in the park", None), ("What is the capital of France?", None),
])
def test_conversion_direction(text, expected):
    assert conversion(text) == expected


@pytest.mark.parametrize("a,b,ok", [
    ("What is 5 km in miles?", "What is 5 miles in km?", False),
    ("How many miles is 5 km?", "5 km in miles?", True),
    ("Convert 70 kg to pounds", "70 kilos in lbs", True),
    ("Convert 70 kg to pounds", "Convert 70 lbs to kg", False),
    ("21 celsius in fahrenheit", "21 fahrenheit in celsius", False),
    ("12 inches in cm", "12 cm in inches", False),
    ("What is 5 km in miles?", "What is 5 km in metres?", False),
])
def test_guard_rejects_swapped_units(a, b, ok):
    assert consistent(a, b)[0] is ok and consistent(b, a)[0] is ok


def test_key_terms_ignores_first_word_and_question_words():
    assert key_terms("What is the capital of France?") == {"france"}
    assert key_terms("Convert 1,000 km") == {"1000"}


@pytest.mark.parametrize("text,kind", [
    ("mail me at a.b@c.io", "email"), ("call +91 98765 43210", "phone"), ("PAN ABCDE1234F", "pan"),
    ("card 4111 1111 1111 1111", "card"), ("key sk-abcdefghijklmnopqrstu", "api_key"),
])
def test_pii_detected(text, kind):
    assert kind in detect_pii(text)


def test_pii_card_requires_luhn_and_clean_text():
    assert "card" not in detect_pii("order 1234 5678 9012 3456 7")
    assert detect_pii("What is the capital of Peru?") == []


def test_exact_key_normalises_whitespace_and_scopes_tenant():
    a = exact_key(req(("user", "hello   world")), "t1")
    assert a == exact_key(req(("user", " hello world ")), "t1")
    assert a != exact_key(req(("user", "hello world")), "t2")
    assert a != exact_key(req(("user", "hello world"), temperature=0.2), "t1")


def test_semantic_view_single_turn_only():
    assert semantic_view(req(("system", "s"), ("user", "q")), "t") is not None
    assert semantic_view(req(("user", "a"), ("assistant", "b"), ("user", "c")), "t") is None


def test_hash_embedder_similarity_ordering():
    e = HashEmbedder(384)
    import numpy as np
    a, b, c = (np.array(e.embed_sync(t)) for t in
               ["What is the capital of France?", "what's the capital of france", "How do I bake sourdough bread?"])
    assert a @ b > a @ c
    assert abs(float(np.linalg.norm(a)) - 1) < 1e-5


def test_router_rules_and_features():
    r = Router(None, 0.5, "small-m", "large-m")
    assert r.decide(req(("user", "What is the capital of Peru?"))).tier == "small"
    hard = req(("user", "Prove step by step that the algorithm's complexity is O(n log n); analyze edge cases "
                        "and compare it with quicksort. Explain why the trade-offs matter."))
    assert r.decide(hard).tier == "large"
    assert r.decide(req(("user", "x")).model_copy(update={"model": "large-m"})).mode == "forced"
    f = extract_features(req(("user", "```python\nprint(1)\n```")))
    assert f["has_code"] == 1.0


def test_circuit_breaker_half_open():
    b = CircuitBreaker(failure_threshold=2, cooldown_s=0.05)
    b.record_failure()
    assert b.state == "closed"
    b.record_failure()
    assert b.state == "open" and not b.allow()
    asyncio.run(asyncio.sleep(0.06))
    assert b.allow() and b.state == "half_open"
    b.record_success()
    assert b.state == "closed"
