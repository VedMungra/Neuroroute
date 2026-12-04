import pytest

from neuroroute.checks import answer_problem


@pytest.mark.parametrize(
    ("query", "answer"),
    [
        ("What is the capital of Australia?", "Canberra"),
        ("How much money did the bakery make?", "$480"),
        ("How many times was Boris Becker runner-up?", "4"),
        ("How many wives did Henry VIII have?", "Six"),
        ("How many moons does Mercury have?", "None"),
        ("How high is Mount Bogong?", "1,986 m"),
        ("Who is the current champion?", "Kimi Antonelli"),
    ],
)
def test_real_answers_pass(query, answer):
    assert answer_problem(query, answer) is None


@pytest.mark.parametrize(
    ("query", "answer", "problem"),
    [
        ("Who won?", "", "empty answer"),
        ("Who won?", "   ", "empty answer"),
        ("Who won the 2026 Nobel Prize in Physics?", "Unknown.", "did not answer"),
        ("What was the household size?", "Unable to determine.", "did not answer"),
        ("Who won?", "I don't know", "did not answer"),
        ("What did he say?", "The answer is not mentioned in the context.", "did not answer"),
        ("How many people live there?", "a lot of people", "no number"),
    ],
)
def test_non_answers_are_caught(query, answer, problem):
    assert problem in (answer_problem(query, answer) or "")


@pytest.mark.parametrize(
    "transcript",
    [
        "",
        " ",
        ".",
        "...",
        "Thank you.",
        "Thank you. Thank you. Thank you.",
        "You",
        "Thanks for watching!",
    ],
)
def test_silence_transcripts_hold_no_question(transcript):
    from neuroroute.checks import heard_nothing

    assert heard_nothing(transcript)


@pytest.mark.parametrize(
    "transcript",
    [
        "What is the capital of France?",
        "Thank you, who won the match?",
        "So what time is it?",
        "por obra",
    ],
)
def test_real_transcripts_are_kept(transcript):
    from neuroroute.checks import heard_nothing

    assert not heard_nothing(transcript)
