"""Career records of film people, for scoring films that are not in the dataset (hypothetical releases).

``data/build_dataset.py`` writes a compact career index next to the dataset:

* ``data/careers.csv.gz``  one row per (person, movie) credit in the IMDb catalogue of rated, non-adult movies with at
  least 1,000 votes: nconst, tconst, startYear, rating, log_votes
* ``data/people.csv.gz``   name lookup for everyone in the index, with the last year they were credited in each role
* ``data/careers.json``    the constants used (catalogue mean rating and log-votes, smoothing)

``film_career_features`` turns "who made this film, and when" into exactly the ``career_*`` columns the v2 models were
trained on, using only movies released in years before the film. ``tests`` in ``predict_new_film.py --check``
confirm it reproduces the dataset's values for every real film.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ["director", "writer", "lead", "cast", "composer", "cinematographer", "editor", "producer"]
COUNT_ROLES = ["cast", "writer", "producer"]
# role in a film -> column in people.csv.gz with the last year the person was credited in that kind of role
# ("cast" means acting credits; appearing as oneself, e.g. in a documentary, is recorded separately as "self")
ROLE_ACTIVITY = {"director": "director", "writer": "writer", "lead": "cast", "cast": "cast", "composer": "composer",
                 "cinematographer": "cinematographer", "editor": "editor", "producer": "producer"}
NCONST = re.compile(r"^nm\d+$")


@dataclass
class CareerIndex:
    history: dict          # nconst -> (years, ratings, log_votes) as numpy arrays
    people: pd.DataFrame   # indexed by nconst
    mu: float
    mu_votes: float
    smoothing: float
    titles: pd.DataFrame | None = None   # tconst -> primaryTitle, startYear, rating, numVotes
    credit_titles: dict | None = None    # nconst -> list of tconst, same order as history

    @classmethod
    def load(cls, data_dir="data") -> "CareerIndex":
        data_dir = Path(data_dir)
        consts = json.loads((data_dir / "careers.json").read_text())
        credits = pd.read_csv(data_dir / "careers.csv.gz")
        history = {n: (g["startYear"].to_numpy(), g["rating"].to_numpy(), g["log_votes"].to_numpy())
                   for n, g in credits.groupby("nconst", sort=False)}
        people = pd.read_csv(data_dir / "people.csv.gz", keep_default_na=False, na_values=[""]).set_index("nconst")
        people["name_lower"] = people["primaryName"].str.lower()
        index = cls(history, people, consts["mean_rating"], consts["mean_log_votes"], consts["smoothing"])
        if (data_dir / "titles.csv.gz").exists():
            index.titles = pd.read_csv(data_dir / "titles.csv.gz").set_index("tconst")
            index.credit_titles = credits.groupby("nconst")["tconst"].agg(list).to_dict()
        return index

    # ---- career statistics -------------------------------------------------------------------------------------
    def person_before(self, nconst: str, year: int):
        """(number of earlier movies, sum of their ratings, sum of their log-votes) for movies before `year`."""
        if nconst not in self.history:
            return 0, 0.0, 0.0
        years, ratings, votes = self.history[nconst]
        m = years < year
        return int(m.sum()), float(ratings[m].sum()), float(votes[m].sum())

    def film_career_features(self, people_by_role: dict, year: int) -> dict:
        """career_* columns for a film released in `year` made by `people_by_role` (role -> list of nconst)."""
        out = {}
        for role in ROLES:
            people = list(dict.fromkeys(people_by_role.get(role, [])))  # each person once per role
            stats = [self.person_before(p, year) for p in people]
            n_total = sum(s[0] for s in stats)
            if people:
                smoothed = [(s[1] + self.smoothing * self.mu) / (s[0] + self.smoothing) for s in stats]
                out[f"career_{role}_rating"] = float(np.mean(smoothed))
                out[f"career_{role}_films"] = float(np.log1p(np.mean([s[0] for s in stats])))
                out[f"career_{role}_votes"] = (sum(s[2] for s in stats) / n_total) if n_total else self.mu_votes
            else:
                out[f"career_{role}_rating"], out[f"career_{role}_films"] = self.mu, 0.0
                out[f"career_{role}_votes"] = self.mu_votes
            if role in COUNT_ROLES:
                out[f"career_{role}_people"] = len(people)
        return out

    # ---- name lookup -------------------------------------------------------------------------------------------
    def resolve(self, who: str, role: str | None = None, year: int | None = None):
        """Turn a name or nconst into (nconst, note). 'new:<name>' means a newcomer with no earlier films."""
        who = who.strip()
        if who.lower().startswith("new:"):
            return f"new:{who[4:].strip()}", "newcomer (no earlier films)"
        if NCONST.match(who):
            if who not in self.people.index:
                return who, "not in the career index (treated as having no earlier films)"
            return who, self.people.loc[who, "primaryName"]
        hits = self.people[self.people["name_lower"] == who.lower()]
        if hits.empty:
            hint = "; ".join(f"{r.primaryName} ({i})" for i, r in self.suggest(who).iterrows()) or "none"
            raise ValueError(f"No one called '{who}' in the career index. Close matches: {hint}. "
                             f"Use an IMDb ID (nm...), or 'new:{who}' for a newcomer with no earlier films.")
        if len(hits) > 1 and role is not None:  # prefer people who have actually worked in this role
            col = f"last_{ROLE_ACTIVITY[role]}"
            in_role = hits[hits[col].notna() | ((hits["last_self"].notna()) if col == "last_cast" else False)]
            hits = in_role if not in_role.empty else hits
        pick = hits.sort_values("n_credits", ascending=False).iloc[0]
        note = pick["primaryName"]
        if len(hits) > 1:
            note += f" (most-credited of {len(hits)} people with this name; pass an nm... ID to choose another)"
        return pick.name, note

    def suggest(self, who: str, n: int = 5) -> pd.DataFrame:
        """Closest names, for typos: people sharing any word of 3+ letters, ranked by spelling similarity."""
        from difflib import SequenceMatcher

        words = [w for w in re.findall(r"\w+", who.lower()) if len(w) >= 3]
        if not words:
            return self.people.iloc[:0]
        pool = self.people[self.people["name_lower"].str.contains("|".join(map(re.escape, words)), regex=True)]
        if pool.empty:  # misspelled everywhere: fall back to names starting with the same letters
            pool = self.people[self.people["name_lower"].str.startswith(who.lower()[:3])]
        score = pool["name_lower"].map(lambda x: SequenceMatcher(None, who.lower(), x).ratio())
        return pool.assign(_s=score + 0.01 * np.log1p(pool["n_credits"])).nlargest(n, "_s")

    def career_summary(self, nconst: str, year: int, best_known: bool = False) -> str:
        n, s, _ = self.person_before(nconst, year)
        if not n:
            return "no earlier films"
        text = f"{n} earlier films, avg {s / n:.1f}"
        if best_known and self.titles is not None and nconst in self.credit_titles:
            years = self.history[nconst][0]
            earlier = [t for t, y in zip(self.credit_titles[nconst], years) if y < year]
            t = self.titles.loc[earlier].sort_values("numVotes").iloc[-1]
            text += f"; best known: {t.primaryTitle} ({t.startYear}, {t.rating})"
        return text

    def genre_share_before(self, nconst: str, year: int, genres: set) -> float:
        """Share of the person's earlier movies that have any of `genres` (0 if no earlier movies)."""
        if self.titles is None or nconst not in self.credit_titles:
            return 0.0
        earlier = [t for t, y in zip(self.credit_titles[nconst], self.history[nconst][0]) if y < year]
        if not earlier:
            return 0.0
        g = self.titles.loc[earlier, "genres"].fillna("").str.split(",")
        return float(np.mean([bool(genres & set(x)) for x in g]))

    def mean_votes_before(self, nconst: str, year: int) -> float:
        """Typical votes of the person's earlier movies (geometric mean); 0 if none."""
        n, _, v = self.person_before(nconst, year)
        return 10 ** (v / n) if n else 0.0


__all__ = ["CareerIndex", "ROLES", "COUNT_ROLES", "ROLE_ACTIVITY"]
