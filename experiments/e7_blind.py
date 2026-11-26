"""E7. Lines written by a person who has not seen any answer (optional, needs data/blind_lines.csv filled in).

python experiments/e7_blind.py template     writes the empty table: one row per option of the 7 final questions
python experiments/e7_blind.py              tests the filled table
"""

import sys

import numpy as np
import pandas as pd

from common import FINAL, QS, QUESTIONS, ROOT, boot, by_option, save, scores, table
from reader.embed import embed, stored
from reader.match import Matcher, Pairs, Spec
from reader.mistakes import LEADS_TO

PATH = ROOT / "data" / "blind_lines.csv"
t = table()

if "template" in sys.argv:
    rows = []
    for q in FINAL:
        x = QUESTIONS[q]
        for o in [x.right] + sorted(o for o in t[t.q == q].plain.unique() if o != x.right):
            rows.append({"q": q, "question": x.text, "answer": o, "right or wrong": "right" if o == x.right else "wrong", "What does a student who chooses this answer think? (one sentence, as a student would write it)": ""})
    pd.DataFrame(rows).to_csv(PATH, index=False, encoding="utf-8-sig")
    print("written", PATH, len(rows), "rows")
    sys.exit()

b = pd.read_csv(PATH, dtype=str, encoding="utf-8-sig").fillna("")
line = b.columns[-1]
if not (b[line].str.len() > 3).all():
    print("not filled in yet:", int((b[line].str.len() <= 3).sum()), "rows are empty")
    sys.exit()
V = stored("potion")
vec = lambda x: embed(x, "potion")
pairs = Pairs(vec)
tr, te = t[t.part == "train"], t[t.part == "test"]
F = {q: pairs.features(q, g.reason.tolist(), g.plain.tolist(), V[g.index]) for q, g in tr.groupby("q")}
res, keep = {}, []
for q in FINAL:
    z = b[b.q == str(q)]
    good = z[z.answer == QUESTIONS[q].right][line].iloc[0]
    by = {}
    for o, l in zip(z.answer, z[line]):
        lab = by_option(q, o)
        if o != QUESTIONS[q].right and lab != "Unclear":
            by.setdefault(lab, []).append((o, l))
    spec = Spec(vec, QUESTIONS[q].right, good, [(lab, " ".join(l for _, l in v), tuple(LEADS_TO[(q, lab)])) for lab, v in by.items()])
    m = Matcher().fit([(pairs.specs[k].labels, F[k], tr[tr.q == k].label.values) for k in QS if k != q])
    g = te[te.q == q]
    P = m.proba(pairs.features(spec, g.reason.tolist(), g.plain.tolist(), V[g.index]))
    p = np.array(spec.labels, dtype=object)[P.argmax(axis=1)]
    P2 = m.proba(pairs.features(q, g.reason.tolist(), g.plain.tolist(), V[g.index]))
    p2 = np.array(pairs.specs[q].labels, dtype=object)[P2.argmax(axis=1)]
    om = np.array([by_option(q, o) for o in g.plain], dtype=object)
    y = g.label.values
    keep.append(pd.DataFrame({"student": g.student.values, "blind": (p == y).astype(int), "mine": (p2 == y).astype(int), "option": (om == y).astype(int), "q": q}))
    print(q, {k: round(100 * float(keep[-1][k].mean()), 1) for k in ("option", "blind", "mine")})
k = pd.concat(keep)
res = {c: float(100 * k.groupby("q")[c].mean().mean()) for c in ("option", "blind", "mine")}
res["boot_blind_minus_option"] = boot(k.student, k.blind, k.option)
save("e7_blind.json", res)
print(res)
