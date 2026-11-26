"""Every check question must separate the right idea from the wrong one."""

import pandas as pd
import pytest

from reader.data import load
from reader.mistakes import BY_KEY, MISTAKES, QUESTIONS, check_question, judge, plain, value


@pytest.mark.parametrize("m", MISTAKES, ids=[f"{m.q}-{m.code}" for m in MISTAKES])
def test_check_question_separates(m):
    texts = set()
    for seed in range(300):
        p = check_question(m.q, m.code, seed)
        assert judge(p, p.right) == "right", p
        for w in p.wrong:
            assert judge(p, w) == "same", (p, w)
        assert p.text != QUESTIONS[m.q].text
        texts.add(p.text)
    assert len(texts) >= 3


def test_every_label_in_the_data_has_a_card():
    t = load()
    labels = set(zip(t.q, t.label)) - {(q, x) for q in t.q.unique() for x in ("Correct", "Unclear")}
    assert labels == set(BY_KEY)
    for q, g in t[t.right == 1].groupby("q"):
        assert {plain(o) for o in g.option.unique()} == {QUESTIONS[q].right}


def test_value():
    assert value("3 1/3") == value("10/3") and value("−3") == -3 and value("0.5") == value("1/2") and value("x") is None
