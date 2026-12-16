"""Feature engineering for the improved IMDb models.

Everything here is a scikit-learn transformer, so it is fit *inside* each
cross-validation fold and on the training split only. That is the main
methodological fix over the original notebooks, which built every dummy
column from the full dataset before splitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, StandardScaler

DATA_COLUMNS = ["runtimeMinutes", "genres", "directors", "writers", "actor"]
PEOPLE_COLUMNS = ["directors", "writers", "actor"]
EXCELLENT_CUTOFF = 7.5  # IMDb ratings have one decimal, so this equals "> 7.4" in the original code


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path).set_index("tconst")
    df["excellent"] = (df["averageRating"] >= EXCELLENT_CUTOFF).astype(int)
    return df


def _split(s: str) -> list[str]:
    return [t for t in str(s).split(",") if t and t != r"\N"]


class PeopleTargetEncoder(BaseEstimator, TransformerMixin):
    """Smoothed target encoding for multi-valued, high-cardinality ID columns.

    For each column (directors, writers, lead actor) a film gets:
      * ``<col>_te``    - the mean, over the people credited, of their smoothed
                          average target on *training* films
                          (sum + m * prior) / (n + m), so a person with one film
                          is pulled strongly toward the global mean;
      * ``<col>_log_n`` - log(1 + number of training films by those people),
                          a "track record" signal.

    ``fit_transform`` cross-fits (out-of-fold), so a training film never sees
    its own label; ``transform`` uses statistics from the whole training set.
    This is the same scheme as ``sklearn.preprocessing.TargetEncoder``, which
    does not support comma-separated multi-label cells.
    """

    def __init__(self, columns=PEOPLE_COLUMNS, smoothing=10.0, cv=5, random_state=0):
        self.columns = columns
        self.smoothing = smoothing
        self.cv = cv
        self.random_state = random_state

    def _stats(self, X: pd.DataFrame, y: np.ndarray):
        stats = {}
        for col in self.columns:
            exploded = pd.DataFrame({"p": X[col].map(_split), "y": y}).explode("p")
            g = exploded.groupby("p")["y"].agg(["sum", "count"])
            stats[col] = (g["sum"].to_dict(), g["count"].to_dict())
        return stats, float(np.mean(y))

    def _encode(self, X: pd.DataFrame, stats, prior) -> np.ndarray:
        m = self.smoothing
        out = np.empty((len(X), 2 * len(self.columns)))
        for j, col in enumerate(self.columns):
            sums, counts = stats[col]
            te, logn = [], []
            for cell in X[col]:
                people = _split(cell)
                vals = [(sums.get(p, 0.0) + m * prior) / (counts.get(p, 0) + m) for p in people]
                te.append(np.mean(vals) if vals else prior)
                logn.append(np.log1p(sum(counts.get(p, 0) for p in people)))
            out[:, 2 * j] = te
            out[:, 2 * j + 1] = logn
        return out

    def fit(self, X, y):
        X = pd.DataFrame(X, columns=self.columns)
        self.stats_, self.prior_ = self._stats(X, np.asarray(y, dtype=float))
        return self

    def fit_transform(self, X, y=None, **fit_params):
        X = pd.DataFrame(X, columns=self.columns).reset_index(drop=True)
        y = np.asarray(y, dtype=float)
        self.fit(X, y)
        is_binary = set(np.unique(y)) <= {0.0, 1.0}
        splitter = (StratifiedKFold if is_binary else KFold)(
            n_splits=self.cv, shuffle=True, random_state=self.random_state
        )
        out = np.empty((len(X), 2 * len(self.columns)))
        for tr, va in splitter.split(X, y if is_binary else None):
            stats, prior = self._stats(X.iloc[tr], y[tr])
            out[va] = self._encode(X.iloc[va], stats, prior)
        return out

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns)
        return self._encode(X, self.stats_, self.prior_)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{s}" for c in self.columns for s in ("te", "log_n")])


def _genre_vectorizer():
    return CountVectorizer(tokenizer=_split, lowercase=False, binary=True, token_pattern=None)


def _n_genres(X):
    return np.asarray(pd.Series(np.ravel(X)).map(lambda s: len(_split(s)))).reshape(-1, 1)


def _n_genres_name(transformer, input_features=None):
    return np.array(["n_genres"])


def _log_runtime(X):
    return np.log(np.asarray(X, dtype=float))


def engineered_features(scale: bool = False, discretize: bool = False, smoothing: float = 10.0):
    """Runtime + genre flags + target-encoded people. ~31 dense columns."""
    numeric_tail = []
    if discretize:  # for Bernoulli naive Bayes: every feature becomes binary
        numeric_tail = [("bins", KBinsDiscretizer(n_bins=5, encode="onehot-dense", strategy="quantile",
                                                  quantile_method="averaged_inverted_cdf"))]
    elif scale:
        numeric_tail = [("scale", StandardScaler())]

    runtime = Pipeline([("log", FunctionTransformer(_log_runtime, feature_names_out="one-to-one")), *numeric_tail])
    people = Pipeline([("te", PeopleTargetEncoder(smoothing=smoothing)), *numeric_tail])
    n_genres = FunctionTransformer(_n_genres, feature_names_out=_n_genres_name)
    if scale and not discretize:
        n_genres = Pipeline([("n", n_genres), ("scale", StandardScaler())])

    return ColumnTransformer(
        [
            ("runtime", runtime, ["runtimeMinutes"]),
            ("genre", _genre_vectorizer(), "genres"),
            ("n_genres", n_genres, "genres"),
            ("people", people, PEOPLE_COLUMNS),
        ],
        sparse_threshold=0.0,
    )


def original_features():
    """Replicates the original notebooks: raw runtime + one-hot genre, director and actor."""
    return ColumnTransformer(
        [
            ("runtime", "passthrough", ["runtimeMinutes"]),
            ("genre", _genre_vectorizer(), "genres"),
            ("dir", _genre_vectorizer(), "directors"),
            ("actor", _genre_vectorizer(), "actor"),
        ]
    )


# ---------------------------------------------------------------------------------------------------------------
# Four rating categories (definition from the class-project README / paper)
# ---------------------------------------------------------------------------------------------------------------
CATEGORIES = ["Terrible", "Poor", "Average", "Excellent"]
CATEGORY_CUTS = np.array([3.55, 5.85, 7.45])  # Terrible <= 3.5 < Poor <= 5.8 < Average <= 7.4 < Excellent


def rating_to_category(rating, cuts=CATEGORY_CUTS) -> np.ndarray:
    """Map ratings (or predicted ratings) to category codes 0..3 (Terrible..Excellent)."""
    return np.digitize(np.asarray(rating, dtype=float), cuts)


class CategoryClassifier(ClassifierMixin, BaseEstimator):
    """Last pipeline step that receives the raw *rating* as y and fits a classifier on its category.

    Earlier steps (the target encoder) therefore encode each person's mean rating, which carries more
    information than their category counts.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, rating_to_category(y))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class RegressionCategorizer(ClassifierMixin, BaseEstimator):
    """Last pipeline step that regresses the rating, then cuts the predicted rating into categories.

    ``tune_cuts=False`` uses the category boundaries themselves. ``tune_cuts=True`` picks the three cut points that
    maximise accuracy on out-of-fold predictions for the training data. Regression toward the mean squeezes
    predictions into the middle, so the best cuts usually sit inside the true boundaries.
    """

    def __init__(self, estimator=None, tune_cuts=False, cv=5, random_state=0):
        self.estimator = estimator
        self.tune_cuts = tune_cuts
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.model_selection import cross_val_predict

        y = np.asarray(y, dtype=float)
        self.classes_ = np.arange(len(CATEGORIES))
        self.cuts_ = CATEGORY_CUTS.copy()
        if self.tune_cuts:
            oof = cross_val_predict(clone(self.estimator), X, y,
                                    cv=KFold(self.cv, shuffle=True, random_state=self.random_state))
            self.cuts_ = self._best_cuts(oof, rating_to_category(y))
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    @staticmethod
    def _best_cuts(pred, truth, passes=4):
        """Coordinate ascent on accuracy over a grid of candidate cut points (keeps cuts ordered)."""
        cuts = CATEGORY_CUTS.copy()
        grid = np.round(np.arange(1.0, 10.0, 0.05), 2)
        acc = lambda c: (np.digitize(pred, c) == truth).mean()
        for _ in range(passes):
            for i in range(len(cuts)):
                lo = cuts[i - 1] if i > 0 else -np.inf
                hi = cuts[i + 1] if i < len(cuts) - 1 else np.inf
                cands = grid[(grid > lo) & (grid < hi)]
                scores = [acc(np.r_[cuts[:i], c, cuts[i + 1:]]) for c in cands]
                cuts[i] = cands[int(np.argmax(scores))]
        return cuts

    def predict_rating(self, X):
        return self.estimator_.predict(X)

    def predict(self, X):
        return np.digitize(self.estimator_.predict(X), self.cuts_)


# ---------------------------------------------------------------------------------------------------------------
# v2: career features (precomputed by data/build_dataset.py from earlier films only) and an ordinal model
# ---------------------------------------------------------------------------------------------------------------
CAREER_ROLES = ["director", "writer", "lead", "cast", "composer", "cinematographer", "editor", "producer"]


def career_columns(roles=CAREER_ROLES) -> list[str]:
    cols = []
    for role in roles:
        cols += [f"career_{role}_rating", f"career_{role}_films", f"career_{role}_votes"]
        if role in ("cast", "writer", "producer"):
            cols.append(f"career_{role}_people")
    return cols


V2_COLUMNS = ["runtimeMinutes", "genres", "startYear", *career_columns()]


def career_features(scale: bool = False, roles=CAREER_ROLES, year: bool = True, regions: bool = False,
                    n_genres: bool = True):
    """v2 inputs: log runtime, genre flags + count, release year, career records of the credited people.

    Nothing here is learned from the training labels, so there is nothing to leak across CV folds; the career
    records were computed from earlier films only when the dataset was built.
    """
    numeric = (["startYear"] if year else []) + career_columns(roles) + (["n_regions"] if regions else [])
    num_step = StandardScaler() if scale else "passthrough"
    n_genres_step = FunctionTransformer(_n_genres, feature_names_out=_n_genres_name)
    runtime = FunctionTransformer(_log_runtime, feature_names_out="one-to-one")
    if scale:
        n_genres_step = Pipeline([("n", n_genres_step), ("scale", StandardScaler())])
        runtime = Pipeline([("log", runtime), ("scale", StandardScaler())])
    parts = [("runtime", runtime, ["runtimeMinutes"]), ("genre", _genre_vectorizer(), "genres")]
    if n_genres:  # the genre count is the sum of the flags; the ordinal model needs it left out
        parts.append(("n_genres", n_genres_step, "genres"))
    if numeric:
        parts.append(("num", num_step, numeric))
    return ColumnTransformer(parts, sparse_threshold=0.0)


class OrdinalLogit(ClassifierMixin, BaseEstimator):
    """Proportional-odds (ordinal) logistic regression via statsmodels' OrderedModel.

    Treats the categories as ordered: one set of coefficients moves a film up or down the
    Terrible < Poor < Average < Excellent scale, and three cut points separate the categories.
    """

    def __init__(self, maxiter=2000):
        self.maxiter = maxiter

    def fit(self, X, y):
        from statsmodels.miscmodels.ordinal_model import OrderedModel

        X = np.asarray(X, dtype=float)
        self.keep_ = X.std(axis=0) > 0  # OrderedModel rejects constant columns
        self.classes_ = np.unique(y)
        model = OrderedModel(np.asarray(y), X[:, self.keep_], distr="logit")
        self.result_ = model.fit(method="bfgs", maxiter=self.maxiter, disp=False)
        self.result_.remove_data()  # keep the fitted parameters, drop the stored training data
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)[:, self.keep_]
        return np.asarray(self.result_.model.predict(self.result_.params, exog=X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


__all__ = [
    "DATA_COLUMNS", "EXCELLENT_CUTOFF", "load_data", "PeopleTargetEncoder",
    "engineered_features", "original_features", "clone",
    "CATEGORIES", "CATEGORY_CUTS", "rating_to_category", "CategoryClassifier", "RegressionCategorizer",
    "CAREER_ROLES", "career_columns", "V2_COLUMNS", "career_features", "OrdinalLogit",
]
