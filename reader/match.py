"""Reading a question that has never been marked.

The teacher writes one line for the correct reasoning and one line for every likely mistake (reader/mistakes.py holds such lines).
The matcher looks at a student's reason and one line and estimates how well they fit. It is trained on OTHER questions, so it can be
used on a new question without a single marked answer.
"""

import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from .mistakes import LEADS_TO, QUESTIONS, mistakes_of

GUESS = ["i guessed", "i do not know why", "because it is the right answer", "i just worked it out", "it looks right", "i am not sure"]
DOUBT = re.compile(r"\b(guess|guessed|dont know|don't know|not sure|no idea|confus|didn'?t understand|random)\b")
NUM = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")
OPS = {
    "add": r"\b(add|added|adding|plus|sum|\+)",
    "take": r"\b(subtract|take away|takeaway|minus|less|difference)|−|(?<=\d)\s*-\s*(?=\d)",
    "times": r"\b(times|timesed|timed|multipl\w*|lots of|x)\b|×|\*",
    "divide": r"\b(divid\w*|share\w*|split|half|÷)|÷",
    "same": r"\b(same|equal|equivalent|common)\b",
    "simplify": r"\b(simpl\w*)\b",
}
OPS = {k: re.compile(v) for k, v in OPS.items()}


def numbers(s: str) -> set:
    return set(NUM.findall(s.lower().replace("−", "-")))


def flags(s: str) -> np.ndarray:
    return np.array([bool(r.search(s.lower())) for r in OPS.values()], float)


class Spec:
    """What the teacher gives for one question: the right option, one line per group, and the wrong option behind every mistake."""

    def __init__(self, vec, right: str, good: str, mistakes: list[tuple[str, str, tuple]]):
        self.right = right
        self.labels = ["Correct", "Unclear"] + [m[0] for m in mistakes]
        self.texts = [good, ""] + [m[1] for m in mistakes]
        self.leads = {m[0]: tuple(m[2]) for m in mistakes}
        self.L = vec([x.lower() if x else "i do not know" for x in self.texts])
        self.num = [numbers(x) for x in self.texts]
        self.flag = np.array([flags(x) for x in self.texts])

    @classmethod
    def of(cls, vec, q: int, names_only: bool = False):
        x = QUESTIONS[q]
        return cls(vec, x.right, x.good, [(m.code, m.name if names_only else m.thinks, LEADS_TO[(q, m.code)]) for m in mistakes_of(q)])


class Pairs:
    """Features of (answer, line) pairs.   vec: function from a list of texts to unit vectors."""

    def __init__(self, vec, names_only: bool = False):
        self.vec = vec
        self.specs = {q: Spec.of(vec, q, names_only) for q in QUESTIONS}
        self.guess = vec(GUESS)

    def features(self, spec, reasons: list[str], options: list[str], V: np.ndarray) -> np.ndarray:
        s = spec if isinstance(spec, Spec) else self.specs[spec]
        right = np.array([o == s.right for o in options], float)
        sim = V @ s.L.T                                # answers x lines
        unclear = (V @ self.guess.T).max(axis=1)
        sim[:, 1] = unclear
        tf = TfidfVectorizer(ngram_range=(1, 1), token_pattern=r"[a-z]+|\d+(?:/\d+)?")
        W = tf.fit_transform([x.lower() for x in [s.texts[0]] + s.texts[2:]] + [r.lower() for r in reasons])
        k = len(s.texts) - 1
        ws = np.insert((W[k:] @ W[:k].T).toarray(), 1, 0.0, axis=1)
        rn = [numbers(r) for r in reasons]
        rf = np.array([flags(r) for r in reasons])
        words = np.array([len(r.split()) for r in reasons], float)
        doubt = np.array([bool(DOUBT.search(r.lower())) for r in reasons], float)
        rank = (-sim).argsort(axis=1).argsort(axis=1).astype(float)
        n, out = len(reasons), []
        for j, lab in enumerate(s.labels):
            if lab == "Correct":
                opt = right
            elif lab == "Unclear":
                opt = np.zeros(n)
            else:
                opt = np.array([o in s.leads[lab] for o in options], float)
            inter = np.array([len(a & s.num[j]) for a in rn], float)
            out.append(np.column_stack([
                sim[:, j], sim[:, j] - sim.max(axis=1), rank[:, j], ws[:, j], ws[:, j] - ws.max(axis=1),
                inter, inter / max(len(s.num[j]), 1), inter / np.maximum([len(a) for a in rn], 1),
                opt, right, np.full(n, float(lab == "Correct")), np.full(n, float(lab == "Unclear")), np.full(n, float(lab not in ("Correct", "Unclear"))),
                words, doubt, np.array([len(a) for a in rn], float), unclear,
                (rf * s.flag[j]).sum(axis=1), (rf != s.flag[j]).sum(axis=1), rf.sum(axis=1), np.full(n, float(len(s.labels))),
            ]))
        return np.stack(out, axis=1)                   # answers x lines x features


class Matcher:
    """data: list of (label names of the question, features, labels) with the features from Pairs.features."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, data, per_question: int = 900):
        """At most per_question answers of every question, so that no question outweighs the others."""
        rng, X, y = np.random.RandomState(self.seed), [], []
        for labs, F, labels in data:
            labels = np.asarray(labels, dtype=object)
            k = rng.permutation(len(labels))[:per_question]
            X.append(F[k].reshape(-1, F.shape[2]))
            y.append(np.array([[l == x for l in labs] for x in labels[k]]).reshape(-1))
        self.model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=150, l2_regularization=5.0, random_state=self.seed)
        self.model.fit(np.vstack(X), np.concatenate(y))
        return self

    def proba(self, F: np.ndarray) -> np.ndarray:
        s = self.model.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(F.shape[:2])
        s = np.clip(s, 1e-4, None)
        return s / s.sum(axis=1, keepdims=True)
