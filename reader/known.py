"""A reader for one KNOWN question (thousands of its answers have been marked): words and word parts of the reason + the chosen option."""

import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")


class KnownReader:
    def __init__(self, labels, options, C=4.0, chars=20000, option_size=1.0):
        self.labels, self.options, self.C, self.chars, self.option_size = list(labels), list(options), C, chars, option_size

    def _x(self, reasons, options, fit=False):
        r = [str(x).lower() for x in reasons]
        o = np.array([[self.option_size * (x == k) for k in self.options] for x in options], np.float32)
        f = (lambda v: v.fit_transform(r)) if fit else (lambda v: v.transform(r))
        return hstack([f(self.words), f(self.parts), csr_matrix(o)]).tocsr().astype(np.float32)

    def fit(self, reasons, options, labels):
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
        self.parts = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=self.chars, dtype=np.float32)
        X = self._x(reasons, options, fit=True)
        m = LogisticRegression(C=self.C, max_iter=400).fit(X, labels)
        self.classes, self.coef, self.bias = list(m.classes_), m.coef_.astype(np.float32), m.intercept_.astype(np.float32)
        return self

    def proba(self, reasons, options) -> pd.DataFrame:
        z = self._x(reasons, options) @ self.coef.T + self.bias
        if len(self.classes) == 2:  # scikit-learn keeps one row of weights for two classes
            z = np.column_stack([np.zeros(len(z)), np.asarray(z).ravel()])
        z = np.asarray(z) - np.asarray(z).max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return pd.DataFrame(p, columns=self.classes).reindex(columns=self.labels, fill_value=0.0)
