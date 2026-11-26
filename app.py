"""Behind the Answer.   Run:  streamlit run app.py   (or double-click START_APP.cmd)"""

import json
import pickle
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from reader.few import choose, features, fit
from reader.match import Pairs, Spec
from reader.mistakes import BY_KEY, QUESTIONS, by_option, check_question, judge, mistakes_of, name_of

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8983", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
KIND = {"Correct reasoning": AQUA, "A mistake": ORANGE, "Cannot tell": GREY}
QLIST = sorted(QUESTIONS)

st.set_page_config(page_title="Behind the Answer", layout="wide")


@st.cache_resource
def readers():
    return joblib.load(ROOT / "models" / "known.joblib")


@st.cache_resource
def matcher():
    return joblib.load(ROOT / "models" / "matcher.joblib")


@st.cache_resource
def new_data():
    return pickle.loads((ROOT / "models" / "new.pkl").read_bytes())


@st.cache_resource(show_spinner="Loading the small language model (about 30 MB, downloaded once)...")
def language_model():
    from reader.embed import embed
    vec = lambda x: embed(list(x), "potion")
    return vec, Pairs(vec)


@st.cache_data
def students() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "models" / "test_students.csv.gz", keep_default_na=False)
    return t.set_index("row")


@st.cache_data
def answers() -> pd.DataFrame:
    from reader.data import load
    from reader.mistakes import plain
    t = load()
    t["plain"] = t.option.map({o: plain(o) for o in t.option.unique()})
    return t


@st.cache_data
def result(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


SURE = json.loads((ROOT / "models" / "limits.json").read_text())["sure"]


def kind_of(label: str) -> str:
    return {"Correct": "Correct reasoning", "Unclear": "Cannot tell"}.get(label, "A mistake")


def style(chart, height=None):
    if height:
        chart = chart.properties(height=height)
    return (
        chart.configure_view(strokeWidth=0, fill=SURFACE)
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
        .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12, orient="top", title=None)
        .configure_title(color=INK, fontSize=15, anchor="start", fontWeight="bold")
    )


def urdu(text: str, bold: bool = False):
    # sums such as −(−5) must be read from left to right inside the Urdu line
    text = re.sub(r"[−+(]*\d(?:[\d./×÷=+−() y°]*[\d)y°])?|y", lambda m: f'<bdi dir="ltr">{m[0]}</bdi>', text)
    css = "font-size:1.12rem;line-height:2.1;font-family:Noto Nastaliq Urdu,Jameel Noori Nastaleeq,Urdu Typesetting,Tahoma,sans-serif;" + ("font-weight:600;" if bold else "")
    st.html(f'<div dir="rtl" lang="ur" style="{css}">{text}</div>')


def q_name(q: int) -> str:
    x = QUESTIONS[q]
    return f"{x.topic}: {x.text if len(x.text) < 70 else x.text[:67] + '...'}"


def options_of(q: int) -> list[str]:
    return readers()[q].options


def group_bars(p: pd.Series, q: int):
    d = pd.DataFrame({"Group": [name_of(q, l) for l in p.index], "share": 100 * p.values, "kind": [kind_of(l) for l in p.index]}).sort_values("share", ascending=False)
    d["label"] = d.share.map(lambda x: f"{x:.0f}%" if x >= 1 else "under 1%")
    y = alt.Y("Group:N", sort=list(d.Group), title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelColor=INK, labelLimit=260))
    bars = alt.Chart(d).mark_bar(height=16, cornerRadiusEnd=4).encode(y=y, x=alt.X("share:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 118])), color=alt.Color("kind:N", scale=alt.Scale(domain=list(KIND), range=list(KIND.values())), legend=None), tooltip=["Group", "label"])
    text = alt.Chart(d).mark_text(align="left", dx=5, color=INK, fontSize=12).encode(y=y, x="share:Q", text="label")
    return style(bars + text, 28 * len(d) + 10)


# ------------------------------------------------------------------------------------------------- page head
st.title("Behind the Answer")
st.markdown("A tick or a cross does not show what a student **understood**. This tool reads the reason that the student wrote.")
one, klass, new, evidence, about = st.tabs(["One student", "My class", "A new question", "Evidence", "About and limits"])

# ------------------------------------------------------------------------------------------------- one student
with one:
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        q = st.selectbox("Question", QLIST, index=QLIST.index(33472), format_func=q_name, key="one_q")
        x = QUESTIONS[q]
        st.markdown(f"#### {x.text}")
        key = f"one_{q}"
        if st.button("Show the answer of a real student") or f"{key}_opt" not in st.session_state:
            n = st.session_state.get("one_n", 0)
            st.session_state["one_n"] = n + 1
            g = students()
            g = g[(g.q == q) & (g.reason.str.len().between(25, 160))]
            if n == 0 and q == 33472:
                r = g[g.label == "Adding across"].iloc[2]
            else:
                want = ["Mistake", "Mistake", "Correct", "Unclear"][n % 4]
                k = g.label.where(g.label.isin(["Correct", "Unclear"]), "Mistake")
                h = g[k == want]
                r = h.sample(1, random_state=n).iloc[0]
            st.session_state[f"{key}_opt"], st.session_state[f"{key}_txt"] = r.plain, r.reason
            st.session_state[f"{key}_expert"] = (r.plain, r.reason, r.label)
        opt = st.radio("The student chose", options_of(q), horizontal=True, key=f"{key}_opt")
        txt = st.text_area("The student wrote (you can change it or write your own)", key=f"{key}_txt", height=90)
        st.caption(f"Right answer: {x.right}. Real answers shown here are from students whom the tool has never seen.")
    with right:
        if not txt.strip():
            st.info("Without a reason the tool cannot say anything. Ask the student: how did you get it?")
        else:
            p = readers()[q].proba([txt], [opt]).iloc[0].sort_values(ascending=False)
            lab, conf, ok = p.index[0], float(p.iloc[0]), opt == x.right
            if conf < SURE:
                st.warning(f"### Not sure\nMost likely: **{name_of(q, lab)}** ({100 * conf:.0f}%). Better ask the student: *Show me each step. What did you do first?*")
            elif lab == "Correct" and ok:
                st.success("### Understood\nRight answer, and the reason is correct.")
            elif lab == "Correct":
                st.warning("### A slip\nThe reason is correct, but another option was chosen. No re-teaching needed: ask the student to check again.")
            elif lab == "Unclear":
                st.warning(f"### {'A tick, but nothing to see behind it' if ok else 'Cannot tell'}\nThe reason does not show what the student was thinking. Ask: *Can you show me the steps?*")
            else:
                m = BY_KEY[(q, lab)]
                st.error(f"### {m.name}\n" + ("**The answer is right, but the reason is not.** " if ok else "") + f"Students in this group think: *{m.thinks}*")
            if lab not in ("Correct", "Unclear"):
                m = BY_KEY[(q, lab)]
                st.markdown(f"**Help:** {m.help}")
                urdu(m.name_ur, True)
                urdu(m.help_ur)
                k = f"probe_{q}_{lab}"
                seed = st.session_state.setdefault(k, 1)
                pr = check_question(q, lab, seed)
                with st.container(border=True):
                    st.markdown(f"**Check question:** {pr.text}")
                    a = st.text_input("The student's new answer", key=f"{k}_{seed}")
                    if a.strip():
                        v = judge(pr, a)
                        if v == "right":
                            st.success(f"Right. {pr.steps}")
                        elif v == "same":
                            st.error(f"The same wrong idea is still there. Right answer: {pr.right}. {pr.steps}")
                        else:
                            st.warning(f"Not right, but a different error. Right answer: {pr.right}. {pr.steps}")
                    elif pr.wrong:
                        st.caption("The numbers are chosen so that the wrong idea gives a different answer than the right one.")
                    if st.button("Another check question"):
                        st.session_state[k] = seed + 1
                        st.rerun()
            st.markdown("**How sure is the tool?**")
            st.altair_chart(group_bars(p, q), width="stretch")
            ex = st.session_state.get(f"{key}_expert")
            if ex and ex[0] == opt and ex[1] == txt:
                st.caption(f"The experts put this answer in the group: **{name_of(q, ex[2])}**. The option alone would say: {name_of(q, by_option(q, opt))}.")

# ------------------------------------------------------------------------------------------------- my class
with klass:
    mode = st.radio("Answers", ["Try it on real students", "Use my own list"], horizontal=True, label_visibility="collapsed")
    a, b, c = st.columns([2.4, 1, 0.8])
    q = a.selectbox("Question", QLIST, index=QLIST.index(89443), format_func=q_name, key="class_q")
    g = None
    if mode.startswith("Try"):
        size = b.slider("Students in the class", 20, 60, 40, 5)
        c.write("")
        if c.button("New class"):
            st.session_state["class_seed"] = st.session_state.get("class_seed", 1) + 1
        g = students()
        g = g[g.q == q].drop_duplicates("student").sample(size, random_state=st.session_state.get("class_seed", 1)).reset_index(drop=True)
        g["who"] = [f"S{i + 1}" for i in range(len(g))]
    else:
        st.markdown("Upload a CSV with the columns **student, option, reason**. Nothing is stored or sent anywhere.")
        st.download_button("Download a template", pd.DataFrame({"student": ["Ali", "Sara"], "option": options_of(q)[:2], "reason": ["i added the top and the bottom", "i made the bottoms the same"]}).to_csv(index=False), "my_class.csv", "text/csv")
        up = st.file_uploader("Your list", type="csv")
        if up is not None:
            d = pd.read_csv(up, dtype=str).fillna("")
            if not {"student", "option", "reason"} <= set(d.columns):
                st.error("The list needs the columns student, option and reason.")
            else:
                bad = sorted(set(d.option.str.strip()) - set(options_of(q)))
                if bad:
                    st.error(f"These options do not belong to the question: {', '.join(bad[:5])}. Possible options: {', '.join(options_of(q))}")
                else:
                    g = pd.DataFrame({"who": d.student, "plain": d.option.str.strip(), "reason": d.reason})
    if g is not None and len(g):
        x = QUESTIONS[q]
        st.markdown(f"#### {x.text}  \nRight answer: **{x.right}**")
        p = readers()[q].proba(g.reason, g.plain)
        g["pred"], g["conf"] = p.idxmax(axis=1).values, p.max(axis=1).values
        g["opt"] = [by_option(q, o) for o in g.plain]
        g["tick"] = g.plain == x.right
        order = ["Correct", *[m.code for m in mistakes_of(q)], "Unclear"]
        cols = [("What the options say", "opt"), ("What the tool reads", "pred")] + ([("What experts marked", "label")] if "label" in g else [])
        d = pd.DataFrame([{"Source": s, "Group": name_of(q, l), "n": int((g[c] == l).sum()), "kind": kind_of(l)} for s, c in cols for l in order])
        base = alt.Chart(d).encode(y=alt.Y("Group:N", sort=[name_of(q, l) for l in order], title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelColor=INK, labelLimit=240)))
        bars = base.mark_bar(height=18, cornerRadiusEnd=4).encode(x=alt.X("n:Q", title="Students", scale=alt.Scale(domain=[0, max(d.n.max() * 1.15, 5)])), color=alt.Color("kind:N", scale=alt.Scale(domain=list(KIND), range=list(KIND.values()))), tooltip=["Source", "Group", alt.Tooltip("n:Q", title="Students")])
        text = base.mark_text(align="left", dx=4, color=INK, fontSize=12).encode(x="n:Q", text="n:Q")
        st.altair_chart(style(alt.layer(bars, text).properties(width=250, height=30 * len(order)).facet(column=alt.Column("Source:N", sort=[s for s, _ in cols], title=None, header=alt.Header(labelFontSize=14, labelColor=INK, labelFontWeight="bold")))))
        if "label" in g:
            n_o, n_t = int((g.opt == g.label).sum()), int((g.pred == g.label).sum())
            st.markdown(f"Put in the same group as the experts did: options only **{n_o} of {len(g)}** students, the tool **{n_t} of {len(g)}**. One class is a small sample; press New class a few times.")
        st.markdown("### Plan for the next lesson")
        left, right = st.columns([1.3, 1], gap="large")
        sure = g[g.conf >= SURE]
        with left:
            some = False
            for m in sorted(mistakes_of(q), key=lambda m: -int((sure.pred == m.code).sum())):
                z = sure[sure.pred == m.code]
                if len(z) == 0:
                    continue
                some = True
                with st.container(border=True):
                    st.markdown(f"**{m.name}: {len(z)} student{'s' if len(z) > 1 else ''}** ({', '.join(z.who)})")
                    for _, r in z.sort_values("conf", ascending=False).head(2).iterrows():
                        st.markdown(f"> {r.plain}: {r.reason}")
                    st.markdown(f"Say: {m.help}")
                    urdu(m.help_ur)
                    pr = check_question(q, m.code, 11)
                    st.markdown(f"Write on the board: **{pr.text}** (right: {pr.right}" + (f", with the wrong idea: {' or '.join(pr.wrong)})" if pr.wrong else ")"))
            if not some:
                st.info("No clear mistake in this class.")
        with right:
            z = sure[(sure.tick) & (sure.pred != "Correct")]
            st.markdown(f"**A tick, but no correct reason: {len(z)}**")
            st.dataframe(z[["who", "reason"]].rename(columns={"who": "Student", "reason": "Wrote"}), hide_index=True, width="stretch", height=min(38 + 35 * max(len(z), 1), 220))
            z = sure[(~sure.tick) & (sure.pred == "Unclear")]
            st.markdown(f"**A cross, but the reason does not show why: {len(z)}**")
            st.dataframe(z[["who", "plain", "reason"]].rename(columns={"who": "Student", "plain": "Chose", "reason": "Wrote"}), hide_index=True, width="stretch", height=min(38 + 35 * max(len(z), 1), 220))
            z = g[g.conf < SURE]
            st.markdown(f"**The tool is not sure, please read yourself: {len(z)}**")
            st.dataframe(z[["who", "plain", "reason"]].rename(columns={"who": "Student", "plain": "Chose", "reason": "Wrote"}), hide_index=True, width="stretch", height=min(38 + 35 * max(len(z), 1), 220))
            out = g.assign(group=[name_of(q, l) for l in g.pred], sure=np.where(g.conf >= SURE, "yes", "no"))[["who", "plain", "reason", "group", "sure"]].rename(columns={"who": "student", "plain": "option"})
            st.download_button("Download the groups", out.to_csv(index=False), "groups.csv", "text/csv")

# ------------------------------------------------------------------------------------------------- a new question
with new:
    st.markdown("Normal AI models need thousands of marked answers of the **same** question. A teacher who writes a new question has none. Here the tool starts from one line per likely mistake, and gets better with every answer that the teacher marks.")
    mode = st.radio("Which question", ["Try it on a real question", "My own question"], horizontal=True, label_visibility="collapsed")
    if mode.startswith("Try"):
        e4 = result("e4_few_potion.json")
        c1, c2 = st.columns([1.5, 1], gap="large")
        q = c1.selectbox("Pretend that this question is new (the model has not been trained on it)", QLIST, index=QLIST.index(33472), format_func=q_name, key="new_q")
        n = c2.select_slider("Answers that the teacher marks", [0, 5, 10, 20, 40, 80], value=20)
        d, t = new_data()[q], answers()
        spec_labels, k = d["labels"], d["n_pool"]
        g = t.loc[d["rows"]].reset_index(drop=True)
        code = {l: i for i, l in enumerate(spec_labels)}
        opts = {o: i for i, o in enumerate(sorted(g.plain.unique()))}
        prior = d["prior"].astype(np.float32)
        V = d["vec"].astype(np.float32) / 230
        X = features(V, g.plain.map(opts).values, len(opts), prior)
        y = g.label.map(code).values
        s = e4["settings"]

        def learn(marked, labels):
            return fit(X, prior, marked, labels, s["strength"], s["C"], soft_rows=np.arange(k))

        refit = lambda got: learn(np.array(got), y[np.array(got)])[:k]
        marked = choose(s["how"], n, X[:k], prior[:k], g.plain.map(opts).values[:k], 1, refit) if n else np.array([], int)
        P = learn(marked, y[marked]) if n else prior
        pred = P.argmax(axis=1)
        te = np.arange(k, len(g))
        om = np.array([by_option(q, o) for o in g.plain], dtype=object)
        lab = np.array(spec_labels, dtype=object)
        acc = {"The options only": 100 * float((om[te] == g.label.values[te]).mean()), "Tool, no marks": 100 * float((lab[prior[te].argmax(axis=1)] == g.label.values[te]).mean()), f"Tool, {n} marks": 100 * float((lab[pred[te]] == g.label.values[te]).mean())}
        if n == 0:
            acc.pop("Tool, 0 marks")
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            st.markdown("**What the teacher writes** (one line for each group)")
            st.dataframe(pd.DataFrame([{"Group": "Correct reasoning", "Line": QUESTIONS[q].good}] + [{"Group": m.name, "Line": m.thinks} for m in mistakes_of(q)]), hide_index=True, width="stretch")
            st.markdown(f"**{len(te)} other students: in the same group as the experts put them**")
            z = pd.DataFrame({"How": list(acc), "share": list(acc.values())})
            z["label"] = z.share.map("{:.0f}%".format)
            ya = alt.Y("How:N", sort=list(acc), title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelColor=INK, labelLimit=180))
            st.altair_chart(style(alt.Chart(z).mark_bar(height=20, cornerRadiusEnd=4).encode(y=ya, x=alt.X("share:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 110])), color=alt.Color("How:N", scale=alt.Scale(domain=list(acc), range=[YELLOW, BLUE, AQUA][:len(acc)]), legend=None), tooltip=["How", "label"]) + alt.Chart(z).mark_text(align="left", dx=5, color=INK, fontSize=13).encode(y=ya, x="share:Q", text="label"), 34 * len(z) + 14), width="stretch")
        with c2:
            if n:
                st.markdown("**The answers that the tool asks the teacher to mark first** (here the experts' marks are used)")
                st.dataframe(pd.DataFrame({"Chose": g.plain.values[marked], "Marked as": [name_of(q, lab[i]) for i in y[marked]], "Tool thought before": [name_of(q, lab[i]) for i in prior[marked].argmax(axis=1)], "Wrote": g.reason.values[marked]}), hide_index=True, width="stretch", height=300)
            else:
                st.info("No marks: the tool uses only the lines on the left and what it learned from the 14 other questions.")
            st.markdown("**Mark some yourself**")
            mine = choose("options", 5, X[:k], prior[:k], g.plain.map(opts).values[:k], 5)
            ed = st.data_editor(pd.DataFrame({"Chose": g.plain.values[mine], "Wrote": g.reason.values[mine], "Your mark": [None] * len(mine)}), column_config={"Your mark": st.column_config.SelectboxColumn(options=[name_of(q, l) for l in spec_labels]), "Chose": st.column_config.Column(disabled=True), "Wrote": st.column_config.Column(disabled=True, width="large")}, hide_index=True, width="stretch", key=f"mark_{q}")
            done = ed["Your mark"].notna().values
            if done.any():
                back = {name_of(q, l): l for l in spec_labels}
                your = np.array([back[v] for v in ed["Your mark"][done]], dtype=object)
                same = int((your == g.label.values[mine][done]).sum())
                st.markdown(f"You and the experts agree on **{same} of {int(done.sum())}** answers.")
    else:
        st.markdown("Write your question, one line per likely mistake, and paste the answers. The matcher was trained on 15 maths questions in English; for another subject or language it has not been tested.")
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            qt = st.text_input("Question", "Calculate 0.3 × 0.2")
            right_o = st.text_input("Right answer", "0.06")
            good = st.text_input("A correct reason", "3 times 2 is 6 and there are two digits after the point, so 0.06.")
            rows = st.data_editor(pd.DataFrame({"Mistake": ["Keeps one decimal place", "Adds instead of multiplying", ""], "Wrong answer it leads to": ["0.6", "0.5", ""], "What the student does (one line)": ["3 times 2 is 6, so 0.6 because both numbers have one digit after the point.", "0.3 add 0.2 is 0.5 (adds the numbers).", ""]}), num_rows="dynamic", hide_index=True, width="stretch")
        with c2:
            raw = st.text_area("Answers, one per line:  answer | reason", "0.6 | because 3 x 2 = 6 and then you put the point back\n0.06 | 3 times 2 is 6 and both have one decimal so two places\n0.5 | i added 3 and 2\n0.6 | i guessed\n0.06 | i just knew it\n0.6 | 2 x 3 is 6 so its 0.6", height=220)
        if st.button("Read the answers", type="primary"):
            ms = [(str(r.iloc[0]).strip(), str(r.iloc[2]).strip(), tuple(z.strip() for z in str(r.iloc[1]).split(",") if z.strip())) for _, r in rows.iterrows() if str(r.iloc[0]).strip() and str(r.iloc[0]) != "None"]
            lines = [l.split("|", 1) for l in raw.splitlines() if "|" in l]
            if not ms or not lines or not good.strip():
                st.error("Please give a correct reason, at least one mistake and at least one answer.")
            else:
                vec, pairs = language_model()
                spec = Spec(vec, right_o.strip(), good, ms)
                o, r = [l[0].strip() for l in lines], [l[1].strip() for l in lines]
                F = pairs.features(spec, r, o, vec([z.lower() for z in r]))
                P = matcher().proba(F)
                nm = ["Correct reasoning", "Cannot tell"] + [m[0] for m in ms]
                st.dataframe(pd.DataFrame({"Answer": o, "Reason": r, "Group": [nm[i] for i in P.argmax(axis=1)], "How sure": [f"{100 * v:.0f}%" for v in P.max(axis=1)]}), hide_index=True, width="stretch")
                st.caption("With no marks at all the tool is right for about three of four students (see Evidence). Treat the groups as a first sorting, not as a verdict.")

# ------------------------------------------------------------------------------------------------- evidence
with evidence:
    e1, e2, e3, e4, e5 = result("e1_hidden.json"), dict(result("e2_known.json")), result("e3_new_potion.json"), result("e4_few_potion.json"), result("e5_known2.json")
    e2["words"] = {**e2["words"], **e5["test"]}  # the reader of the app itself (a little smaller than the one of experiment 2)
    st.markdown(f"All numbers come from **{e1['answers']:,} real answers of {e1['students']:,} students** to 15 questions, marked by experts (MIME data set). Tests are on students whom the model has never seen.")
    a, b = st.columns(2, gap="large")
    with a:
        z = pd.DataFrame([{"Mark": m, "Reason": k2, "share": v} for m, d in (("Right answers (tick)", e1["right_kind"]), ("Wrong answers (cross)", e1["wrong_kind"])) for k2, v in (("Correct reasoning", d["Correct"]), ("A mistake", d["Mistake"]), ("Cannot tell", d["Unclear"]))])
        z["label"] = z.share.map(lambda v: f"{v:.0f}%" if v >= 4 else "")
        base = alt.Chart(z).encode(y=alt.Y("Mark:N", title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelColor=INK, labelLimit=180)), order=alt.Order("ord:Q")).transform_calculate(ord="datum.Reason == 'Correct reasoning' ? 0 : datum.Reason == 'A mistake' ? 1 : 2")
        st.altair_chart(style((base.mark_bar(height=34, stroke=SURFACE, strokeWidth=2).encode(x=alt.X("share:Q", stack="zero", title="% of answers"), color=alt.Color("Reason:N", scale=alt.Scale(domain=list(KIND), range=list(KIND.values()))), tooltip=["Mark", "Reason", alt.Tooltip("share:Q", format=".1f", title="%")])).properties(title="What a tick and a cross hide"), 250), width="stretch")
        w = e1["wrong_with_expected_mistake"]
        st.markdown(f"Every wrong option is meant to stand for one mistake. In {w['n']:,} wrong answers the reason showed that mistake in only **{w['shows_it']:.0f}%**; in {w['unclear']:.0f}% nothing could be seen, in {w['another_mistake']:.0f}% it was another mistake, and {w['correct_reason']:.1f}% had a correct reason (a slip). {e1['right_kind']['Unclear'] + e1['right_kind']['Mistake']:.0f}% of the right answers came without a correct reason.")
    with b:
        st.markdown("**Known questions** (thousands of marked answers): students put in the same group as by the experts")
        names = {"option map": "Options only (today)", "option, learned": "Options only, learned from data", "words": "Words + option (the app)", "emb potion": "Static vectors (potion, 30 MB)", "emb minilm": "Sentence model (MiniLM, 90 MB)", "emb bge": "Sentence model (bge-small, 130 MB)", "words + minilm": "Words + MiniLM", "words + bge": "Words + bge-small", "words + potion": "Words + potion"}
        st.dataframe(pd.DataFrame([{"Method": names.get(k2, k2), "Right group (%)": round(v["right_group"], 1), "Mistakes found (%)": round(v["mistakes_found"], 1), "Precision (%)": round(v["mistake_precision"], 1), "MAP@3": f"{v['map3']:.3f}" if "map3" in v else "", "Seconds": round(v["seconds"])} for k2, v in e2.items() if not k2.startswith("_")]), hide_index=True, width="stretch")
        st.caption("Mistakes found: of the students with a mistake, how many are in the right mistake group. Seconds: training and testing all 15 questions on a laptop without a graphics card.")
    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        z = pd.DataFrame([{"Question": QUESTIONS[int(q)].topic, "Method": nm, "share": v, "part": "final" if int(q) in sorted(QUESTIONS)[1::2] else "design"} for nm, key in (("Options only", "option map"), ("Tool, no marks", "matcher")) for q, v in e3[key]["all"]["per_question"].items()])
        o = z[z.Method == "Tool, no marks"].sort_values("share", ascending=False).Question.tolist()
        line = alt.Chart(z).mark_line(color=GRID, strokeWidth=3).encode(y=alt.Y("Question:N", sort=o, title=None, axis=alt.Axis(labelLimit=220, labelColor=INK, labelOverlap=False)), x=alt.X("share:Q", title="Right group (%)", scale=alt.Scale(domain=[40, 100])), detail="Question:N")
        pts = alt.Chart(z).mark_point(filled=True, size=90, opacity=1, stroke=SURFACE, strokeWidth=1).encode(y=alt.Y("Question:N", sort=o, title=None), x="share:Q", color=alt.Color("Method:N", scale=alt.Scale(domain=["Options only", "Tool, no marks"], range=[YELLOW, BLUE])), tooltip=["Question", "Method", alt.Tooltip("share:Q", format=".1f", title="Right group (%)")])
        st.altair_chart(style((line + pts).properties(title="A new question, not one marked answer"), 540), width="stretch")
        m, om = e3["matcher"]["all"]["right_group"], e3["option map"]["all"]["right_group"]
        ci = e3["boot_all"]["diff_ci"]
        st.markdown(f"Mean over 15 questions: options only {om:.0f}%, tool without any mark **{m:.0f}%**; better in every question. Pooled difference {e3['boot_all']['diff']:+.1f} points (95% interval {ci[0]:+.1f} to {ci[1]:+.1f}).")
    with b:
        rows = []
        for key, v in e4["all"].items():
            h, n = key.split("|")
            if h == e4["settings"]["how"] and int(n) <= 160:
                rows.append({"marks": int(n), "share": v["acc"], "Method": "Lines + marks (the tool)"})
            if h == "random" and int(n):
                rows.append({"marks": int(n), "share": v["acc_no_matcher"], "Method": "Marks only"})
        z = pd.DataFrame(rows)
        full = e5["full_mean_over_questions"]
        lines = alt.Chart(z).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(x=alt.X("marks:Q", title="Answers marked by the teacher"), y=alt.Y("share:Q", title="Right group (%)", scale=alt.Scale(domain=[55, 90])), color=alt.Color("Method:N", scale=alt.Scale(domain=["Lines + marks (the tool)", "Marks only"], range=[BLUE, ORANGE])), tooltip=["Method", "marks", alt.Tooltip("share:Q", format=".1f", title="Right group (%)")])
        r = alt.Chart(pd.DataFrame({"y": [full, om], "t": [f"thousands of marks: {full:.0f}%", f"options only: {om:.0f}%"]}))
        st.altair_chart(style((lines + r.mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y="y:Q") + r.mark_text(align="right", dy=-7, color=MUTED, fontSize=12).encode(x=alt.value("width"), y="y:Q", text="t")).properties(title="How many answers must the teacher mark?"), 540), width="stretch")
        st.caption("Mean over 15 questions and 5 repeats. Settings were chosen on 8 questions only; for the other 7 see the report.")
    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        z = pd.DataFrame(e5["coverage_curve"])
        st.altair_chart(style(alt.Chart(z).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=60, color=BLUE)).encode(x=alt.X("read:Q", title="Answers that the tool sorts by itself (%), surest first"), y=alt.Y("right:Q", title="In the right group (%)", scale=alt.Scale(domain=[80, 100])), tooltip=[alt.Tooltip("read:Q", title="Sorted (%)"), alt.Tooltip("right:Q", format=".1f", title="Right group (%)")]).properties(title="Saying 'not sure' helps (known questions)"), 260), width="stretch")
        ns = e5["not_sure"][0]
        st.markdown(f"With the limit used in the app the tool sorts {ns['read_by_tool']:.0f}% of the answers and is right for {ns['right_group']:.0f}% of them; the rest goes to the teacher.")
    with b:
        rb = e5["right_but_not_understood"]
        st.markdown("**Other results**")
        st.markdown(f"- Right answers without a correct reason: the tool finds {rb['found']:.0f}% of them, and {rb['precision']:.0f}% of its warnings are true.\n- Right answers with a real mistake behind them are rare ({e5['right_but_mistake']['true']} of {rb['n_right']:,}) and hard: it finds {e5['right_but_mistake']['found']:.0f}% ({e5['right_but_mistake']['precision']:.0f}% of these warnings are true).\n- Spelling: with 10% of the letters changed the right group falls from {e5['test']['right_group']:.0f}% to {e5['spelling_noise']['0.1']:.0f}%.\n- Two copies of the same text were marked the same by the experts in {e1['same_text_labelled_twice']['agree']:.0f}% of cases, so 100% cannot be reached.\n- The official split of the data set has {e1['official_split']['student_answered_same_question_in_train']} of {e1['official_split']['test_rows']:,} real test answers from a student who answered the same question in the training part; here students are kept apart.")

# ------------------------------------------------------------------------------------------------- about
with about:
    st.markdown(
        """
### What this is
A research prototype for teachers. Students answer a question and write one sentence about how they got it. The tool sorts the sentences: correct
reasoning, a known mistake, or nothing to see. For every mistake there is a short help (English and Urdu) and a check question.

### How it works
- **Known questions:** a small text model (words, word parts and the chosen option) trained on thousands of marked answers.
- **New questions:** the teacher writes one line per likely mistake. A matcher, trained on other questions, compares each reason with each line (small
  static language model, word and number overlap, the option). A few marked answers make it better.
- **Check questions** are made by a program, not by a language model. 39 generators are tested: the wrong idea always gives a different answer than the right one.

### What it does not do
- It does not give grades and should not be used for grades. It sorts sentences so that the teacher knows whom to talk to.
- It reads one sentence. A child who cannot write what he or she thinks is not a child who does not think.
- The data are from a British platform, in English, for grades 5 to 8. It has **not** been tested with children in Pakistan, or on answers in Urdu or Roman Urdu.
- The Urdu help was written with AI help and has to be checked by a teacher before use.
- The lines for the mistakes were written after reading some example answers. A teacher's own lines may work less well.
- Whether students learn more with it was not tested.

### Data
MIME (Misunderstandings in Math Explanations), Vanderbilt University and The Learning Agency, answers from the Eedi platform, CC BY-NC 4.0. 14,368 of the
51,763 rows are paraphrases made by a language model; they are not used here.

### Privacy
Everything runs on this computer. Nothing that you type or upload is stored or sent anywhere.
"""
    )
