"""The parts behind the app: data, models, choosing which answers to mark."""

import json
import pickle

import joblib
import numpy as np
import pytest

from reader.data import ROOT, load, part
from reader.few import choose, features, fit
from reader.mistakes import QUESTIONS, by_option, plain


@pytest.fixture(scope="module")
def t():
    x = load()
    x["plain"] = x.option.map({o: plain(o) for o in x.option.unique()})
    return x


def test_only_real_students_and_no_student_on_both_sides(t):
    assert len(t) == 37395 and t.student.nunique() == 20978
    assert t.groupby("student").part.nunique().max() == 1
    assert {part(u) for u in range(200)} == {"train", "val", "test"}


def test_numbers_behind_the_headline(t):
    r = t[t.right == 1]
    assert round(100 * (r.label != "Correct").mean(), 1) == 25.2
    w = t[t.right == 0]
    exp = np.array([by_option(q, o) for q, o in zip(w.q, w.plain)], dtype=object)
    k = ~np.isin(exp, ["Correct", "Unclear"])
    assert round(100 * float((exp == w.label.values)[k].mean()), 1) == 57.9


def test_known_readers_beat_the_options(t):
    readers = joblib.load(ROOT / "models" / "known.joblib")
    te = t[t.part == "test"]
    a = b = n = 0
    for q, g in te.groupby("q"):
        p = readers[q].proba(g.reason, g.plain).idxmax(axis=1).values
        a += (p == g.label.values).sum()
        b += (np.array([by_option(q, o) for o in g.plain], dtype=object) == g.label.values).sum()
        n += len(g)
    assert a / n > 0.83 and a / n > b / n + 0.14


def test_new_question_data_is_consistent(t):
    new = pickle.loads((ROOT / "models" / "new.pkl").read_bytes())
    assert set(new) == set(QUESTIONS)
    for q, d in new.items():
        g = t.loc[d["rows"]]
        assert (g.q == q).all()
        assert (g.part.values[: d["n_pool"]] != "test").all() and (g.part.values[d["n_pool"]:] == "test").all()
        assert np.allclose(d["prior"].astype(float).sum(axis=1), 1, atol=0.01)


def test_marks_help_and_soft_marks_keep_the_start():
    rng = np.random.RandomState(0)
    V = rng.normal(size=(200, 20)).astype(np.float32)
    y = (V[:, 0] > 0).astype(int)
    prior = np.column_stack([np.full(200, 0.6), np.full(200, 0.4)])
    X = features(V, np.zeros(200, int), 1, prior)
    assert (fit(X, prior, np.array([], int), np.array([], int)).argmax(1) == 0).mean() > 0.9
    m = choose("random", 80, X, prior, np.zeros(200, int), 0)
    assert (fit(X, prior, m, y[m]).argmax(1) == y).mean() > 0.75


@pytest.mark.parametrize("how", ["random", "options", "clusters"])
def test_choose_gives_different_answers(how):
    rng = np.random.RandomState(0)
    X, o = rng.normal(size=(100, 8)), rng.randint(0, 4, 100)
    m = choose(how, 20, X, np.full((100, 3), 1 / 3), o, 1)
    assert len(set(m.tolist())) == 20


def test_results_are_there():
    for f in ("e1_hidden", "e2_known", "e3_new_potion", "e4_few_potion", "e5_known2", "e6_failed"):
        assert json.loads((ROOT / "results" / f"{f}.json").read_text(encoding="utf-8"))
