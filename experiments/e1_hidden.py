"""E1. What does a tick or a cross hide?   And three checks of the data."""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import ROOT, save, table

t = table()
right, wrong = t[t.right == 1], t[t.right == 0]
share = lambda g: {k: round(100 * float((g.kind == k).mean()), 1) for k in ("Correct", "Unclear", "Mistake")}
out = {"answers": len(t), "students": int(t.student.nunique()), "questions": int(t.q.nunique()), "right": len(right), "wrong": len(wrong), "right_kind": share(right), "wrong_kind": share(wrong)}
# a wrong option "stands for" one mistake. How often does the reason show that mistake?
from reader.mistakes import by_option  # noqa: E402
w = wrong.assign(expected=[by_option(q, o) for q, o in zip(wrong.q, wrong.plain)])
m = w[~w.expected.isin(["Unclear", "Correct"])]
out["wrong_with_expected_mistake"] = {"n": len(m), "shows_it": round(100 * float((m.expected == m.label).mean()), 1), "unclear": round(100 * float((m.label == "Unclear").mean()), 1), "another_mistake": round(100 * float(((m.kind == "Mistake") & (m.expected != m.label)).mean()), 1), "correct_reason": round(100 * float((m.label == "Correct").mean()), 1)}
out["per_question"] = {int(q): {"n": len(g), "right": round(100 * float(g.right.mean())), "right_without_correct_reason": round(100 * float((g[g.right == 1].kind != "Correct").mean())), "wrong_without_visible_mistake": round(100 * float((g[g.right == 0].kind != "Mistake").mean()))} for q, g in t.groupby("q")}
# data checks
raw = pd.read_csv(ROOT / "data" / "raw" / "mime.csv", low_memory=False)
out["synthetic"] = int((raw.Source == "synthetic").sum()); out["rows"] = len(raw)
te, tr = t[t.official == "test"], set(zip(t[t.official == "train"].student, t[t.official == "train"].q))
same = [(s, q) in tr for s, q in zip(te.student, te.q)]
out["official_split"] = {"test_rows": len(te), "student_answered_same_question_in_train": int(sum(same)), "student_seen_in_train": int(te.student.isin(set(t[t.official == "train"].student)).sum())}
norm = t.reason.map(lambda s: re.sub(r"[^a-z0-9/.]+", " ", s.lower()).strip())
g = t.assign(norm=norm).groupby(["q", "option", "norm"])
pairs = [(x.label.iloc[0], x.label.iloc[1]) for _, x in g if len(x) > 1 and x.norm.iloc[0]]
a, b = zip(*pairs)
out["same_text_labelled_twice"] = {"pairs": len(pairs), "agree": round(100 * float(np.mean(np.array(a) == np.array(b))), 1), "kappa": round(float(cohen_kappa_score(a, b)), 2)}
save("e1_hidden.json", out)
print({k: v for k, v in out.items() if k != "per_question"})
for q, v in out["per_question"].items():
    print(q, v)
