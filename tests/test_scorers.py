import pytest

from neuroroute.answers import canonical, majority, parse_answer
from neuroroute.eval.scorers import exact_match, lenient_match, numeric_match, score, token_f1


def test_parse_answer():
    assert parse_answer("Reasoning here.\nAnswer: Paris") == "Paris"
    assert parse_answer("**Answer:** 42\n") == "42"
    assert parse_answer("answer: first\nmore\nAnswer: second") == "second"
    assert parse_answer("just a line") == "just a line"
    # the answer repeated after "Answer:" on the same line
    assert (
        parse_answer("South Carolina is the Palmetto State. Answer: South Carolina.")
        == "South Carolina."
    )
    assert parse_answer("<expr>1/2</expr> Answer: 0.5") == "0.5"
    assert parse_answer("Final answer: 42") == "42"
    assert parse_answer("**Answer**: Paris") == "Paris"
    # an empty "Answer:" line falls back to the last line
    assert parse_answer("Answer:\nParis") == "Paris"
    assert parse_answer("") == ""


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


def test_doc_short_sentence_containing_gold_is_correct():
    gold = ["executed every soldier", "reneged"]
    s = score("doc", "He reneged on the surrender terms.", gold)
    assert s["correct"] and s["contains"] and s["f1"] < 0.67  # F1 alone would miss it
    assert score("doc", "He reneged on them.", gold)["correct"]
    # Too long: a list of guesses that happens to include the gold does not pass.
    long = "He reneged on promises, burned the city, spared artisans and took many captives away"
    assert not score("doc", long, gold)["correct"]
    # The gold must appear whole, not as part of another word.
    assert not score("doc", "He renegotiated.", gold)["correct"]


def test_current_scoring():
    assert score("current", "Max Verstappen won it", ["Max Verstappen"])["correct"]
    assert not score("current", "Lando", ["Max Verstappen"])["correct"]


# Typographic characters the models write: found as scoring misses in the stored answers.
@pytest.mark.parametrize(
    ("category", "pred", "gold"),
    [
        ("doc", "connection\u2011oriented operations.", ["connection-oriented operations"]),
        ("doc", "mid\u201118th century.", ["mid-18th century"]),
        ("doc", "In C\u2084 plants.", ["in C4 plants"]),
        ("fact", "Luther\u2019s Bible", ["Luther's Bible"]),
        ("math", "1\u202f986", "1986"),
    ],
)
def test_typographic_characters_score_like_plain_ones(category, pred, gold):
    from neuroroute.eval.scorers import score

    assert score(category, pred, gold)["correct"]


def test_dashes_between_numbers_are_not_minus_signs():
    from neuroroute.answers import extract_number

    assert extract_number("10\u201320 people") == 20.0  # a range, not 10 and -20
    assert extract_number("\u22127 degrees") == -7.0  # the minus sign is one
