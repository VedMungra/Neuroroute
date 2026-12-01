from neuroroute.answers import canonical, majority, parse_answer
from neuroroute.eval.scorers import exact_match, lenient_match, numeric_match, score, token_f1


def test_parse_answer():
    assert parse_answer("Reasoning here.\nAnswer: Paris") == "Paris"
    assert parse_answer("**Answer:** 42\n") == "42"
    assert parse_answer("answer: first\nmore\nAnswer: second") == "second"
    assert parse_answer("just a line") == "just a line"


def test_majority_and_agreement():
    ans, agree = majority(["Paris", "paris.", "Lyon"])
    assert ans == "Paris" and agree == 2 / 3
    assert majority(["$1,200", "1200", "1200.0"])[1] == 1.0
    assert canonical("The Beatles") == "beatles"


def test_fact_scoring():
    golds = ["Canberra", "Canberra, Australia"]
    assert exact_match("canberra", golds)
    assert lenient_match("Canberra, ACT", golds)
    assert not lenient_match("It is definitely not Sydney but maybe Canberra or Perth", golds)
    assert score("fact", "Sydney", golds)["correct"] is False


def test_math_scoring():
    assert numeric_match("The total is $1,250.00", "1250")
    assert not numeric_match("1249", "1250")
    assert score("math", "18", "18")["correct"]


def test_doc_scoring():
    assert token_f1("the Denver Broncos", "Denver Broncos") == 1.0
    assert score("doc", "Denver Broncos team", ["Denver Broncos"])["correct"]
    assert not score("doc", "Carolina", ["Denver Broncos"])["correct"]


def test_current_scoring():
    assert score("current", "Max Verstappen won it", ["Max Verstappen"])["correct"]
    assert not score("current", "Lando", ["Max Verstappen"])["correct"]
