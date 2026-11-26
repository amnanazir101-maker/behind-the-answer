"""The pages of the app work from start to end."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, at.exception
    return at


def words(at):
    return " ".join([m.value for m in at.markdown] + [e.value for e in at.error] + [e.value for e in at.warning] + [e.value for e in at.success] + [e.value for e in at.info] + [c.value for c in at.caption])


def test_first_page(app):
    assert "Behind the Answer" in app.title[0].value
    assert "Adds tops and bottoms" in words(app)
    assert "Check question" in words(app)


def test_own_reason_and_check_question():
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.radio(key="one_33472_opt").set_value("3/8")
    at.text_area(key="one_33472_txt").set_value("i added 1 and 2 and then 3 and 5 so 3/8").run()
    assert not at.exception
    assert "Adds tops and bottoms" in " ".join(e.value for e in at.error)
    from reader.mistakes import check_question
    k = "probe_33472_Adding across_1"
    p = check_question(33472, "Adding across", 1)
    at.text_input(key=k).set_value(p.wrong[0]).run()
    assert "same wrong idea" in " ".join(e.value for e in at.error)
    at.text_input(key=k).set_value(p.right).run()
    assert any(s.value.startswith("Right.") for s in at.success)


def test_right_answer_without_a_reason():
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.radio(key="one_33472_opt").set_value("11/15")
    at.text_area(key="one_33472_txt").set_value("i just guessed").run()
    assert not at.exception
    w = words(at)
    assert "nothing to see behind it" in w or "Not sure" in w
    at.text_area(key="one_33472_txt").set_value("").run()
    assert "Without a reason" in words(at)


@pytest.mark.parametrize("q", [31772, 32835, 104665])
def test_class_page(q):
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.selectbox(key="class_q").set_value(q).run()
    assert not at.exception
    assert "Plan for the next lesson" in words(at)


@pytest.mark.parametrize("n", [0, 20])
def test_new_question_page(n):
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.select_slider[0].set_value(n).run()
    assert not at.exception
    assert "in the same group as the experts" in words(at)


def test_own_question():
    at = AppTest.from_file(APP, default_timeout=300).run()
    next(r for r in at.radio if "My own question" in r.options).set_value("My own question").run()
    assert not at.exception
    next(b for b in at.button if b.label == "Read the answers").click().run()
    assert not at.exception, at.exception
    t = next(d.value for d in at.dataframe if "Group" in d.value.columns and "Reason" in d.value.columns)
    got = dict(zip(t.Reason, t.Group))
    print(got)
    assert got["i guessed"] == "Cannot tell"
    assert got["because 3 x 2 = 6 and then you put the point back"] in ("Keeps one decimal place", "Cannot tell")
    assert got["i added 3 and 2"] in ("Adds instead of multiplying", "Cannot tell")
