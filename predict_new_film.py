"""Predict the rating category of a hypothetical film with the final v2 model.

Describe the film by its release year, runtime, genres and the people who make it. People can be given by name
(as on IMDb), by IMDb ID (nm...), or as 'new:<name>' for a newcomer with no earlier films. The first --cast member
is the lead. Each person's record is taken from movies released *before* the given year, exactly as for the films
the model was trained on.

Example:
    python predict_new_film.py --year 2027 --runtime 150 --genres Biography,Drama,History \\
        --director "Christopher Nolan" --writer "Christopher Nolan" \\
        --cast "Cillian Murphy" "Emily Blunt" "Matt Damon" --composer "Ludwig Göransson" \\
        --cinematographer "Hoyte Van Hoytema" --editor "Jennifer Lame" --producer "Emma Thomas"

    python predict_new_film.py --json my_film.json      # same fields as the flags, e.g. {"year": 2027, ...}
    python predict_new_film.py --check                  # verify against real films (see check())
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import warnings

import numpy as np
import pandas as pd

from careers import CareerIndex
from features import CATEGORIES, career_columns, load_data

warnings.filterwarnings("ignore")
DATA_FILE = "data/projectData_2026-12-15.csv"
PEOPLE_ROLES = ["director", "writer", "cast", "composer", "cinematographer", "editor", "producer"]


def default_model_path():
    return sorted(glob.glob("models/v2_four_category_*_all_films.joblib"))[-1]


class FilmScorer:
    """Loads the model, the career index and the genre list once; scores any number of films."""

    def __init__(self, model_path=None, data_dir="data"):
        import joblib

        self.model_path = model_path or default_model_path()
        self.model = joblib.load(self.model_path)
        self.index = CareerIndex.load(data_dir)
        films = load_data(DATA_FILE)
        self.genres = sorted({g for s in films["genres"] for g in s.split(",")})
        self.runtime_range = (int(films["runtimeMinutes"].min()), int(films["runtimeMinutes"].max()))

    def rows(self, specs: list[dict]) -> pd.DataFrame:
        """Model input rows for films given as {year, runtime, genres, director: [nconst], writer: [...], ...}."""
        out = []
        for s in specs:
            by_role = {r: list(s.get(r, [])) for r in PEOPLE_ROLES}
            by_role["lead"] = by_role["cast"][:1]
            by_role["cast"] = list(dict.fromkeys(by_role["cast"]))[:3]
            row = {"runtimeMinutes": s["runtime"], "genres": ",".join(s["genres"]), "startYear": s["year"]}
            row.update(self.index.film_career_features(by_role, s["year"]))
            out.append(row)
        return pd.DataFrame(out)[["runtimeMinutes", "genres", "startYear", *career_columns()]]

    def proba(self, specs: list[dict]) -> np.ndarray:
        return self.model.predict_proba(self.rows(specs))

    def resolve(self, raw: dict) -> tuple[dict, list[tuple]]:
        """Names -> IDs. Returns the spec with IDs and a list of (role, input, matched, career summary) rows."""
        spec = {"year": int(raw["year"]), "runtime": float(raw["runtime"]),
                "genres": [g.strip() for g in (raw["genres"].split(",") if isinstance(raw["genres"], str)
                                               else raw["genres"])]}
        unknown = [g for g in spec["genres"] if g not in self.genres]
        if unknown:
            raise ValueError(f"Unknown genre(s) {unknown}. Choose from: {', '.join(self.genres)}")
        table = []
        for role in PEOPLE_ROLES:
            names = raw.get(role) or []
            names = [names] if isinstance(names, str) else names
            ids = []
            for name in names:
                nconst, note = self.index.resolve(name, role="cast" if role == "cast" else role, year=spec["year"])
                ids.append(nconst)
                summary = "—" if nconst.startswith("new:") else self.index.career_summary(nconst, spec["year"])
                table.append((role, name, f"{note} [{nconst}]" if not nconst.startswith("new:") else note, summary))
            spec[role] = ids
        return spec, table

    def warnings_for(self, spec: dict) -> list[str]:
        w = []
        lo, hi = self.runtime_range
        if not lo <= spec["runtime"] <= hi:
            w.append(f"runtime {spec['runtime']:.0f} is outside the {lo}-{hi} minutes seen in training")
        if spec["year"] > 2027:
            w.append("the model was trained on films up to 2026; predictions for later years extrapolate")
        if not spec.get("cast"):
            w.append("no cast given: the cast and lead are treated as having no earlier films")
        return w


def report(scorer: FilmScorer, raw: dict) -> dict:
    spec, table = scorer.resolve(raw)
    p = scorer.proba([spec])[0]
    pred = CATEGORIES[int(np.argmax(p))]
    print(f"\nModel: {scorer.model_path}")
    print(f"Film:  {raw.get('title', 'hypothetical film')} ({spec['year']}), {spec['runtime']:.0f} min, "
          f"{', '.join(spec['genres'])}\n")
    print(pd.DataFrame(table, columns=["role", "given", "matched", f"record before {spec['year']}"]).to_string(index=False))
    print("\nPredicted category: " + pred)
    for c, v in zip(CATEGORIES, p):
        print(f"  {c:<10} {v:6.1%}  {'█' * int(round(v * 40))}")
    for w in scorer.warnings_for(spec):
        print(f"Note: {w}")
    return {"prediction": pred, "probabilities": dict(zip(CATEGORIES, map(float, p)))}


def check(scorer: FilmScorer, n=500, seed=0) -> None:
    """Score real films through the hypothetical-film path and compare with scoring their dataset rows."""
    films = load_data(DATA_FILE).sample(n, random_state=seed)
    split = lambda s: [] if s in ("", r"\N") else s.split(",")
    specs = [{"year": int(f.startYear), "runtime": f.runtimeMinutes, "genres": f.genres.split(","),
              "director": split(f.directors), "writer": split(f.writers),
              "cast": list(dict.fromkeys([f.actor, *split(f.cast)])), "composer": split(f.composer),
              "cinematographer": split(f.cinematographer), "editor": split(f.editor), "producer": split(f.producers)}
             for f in films.itertuples()]
    a = scorer.proba(specs)
    b = scorer.model.predict_proba(films)
    same = (a.argmax(1) == b.argmax(1)).mean()
    print(f"{n} real films scored both ways: same predicted category for {same:.1%}, "
          f"largest probability difference {np.abs(a - b).max():.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title")
    ap.add_argument("--year", type=int)
    ap.add_argument("--runtime", type=float, help="minutes")
    ap.add_argument("--genres", help="comma-separated, up to 3, e.g. Action,Sci-Fi")
    for role in PEOPLE_ROLES:
        ap.add_argument(f"--{role}", nargs="+", default=[], metavar="NAME")
    ap.add_argument("--json", help="JSON file with the same fields (title, year, runtime, genres, director, ...)")
    ap.add_argument("--model", help="saved model to use (default: final v2 model trained on all films)")
    ap.add_argument("--check", action="store_true", help="verify against real films and exit")
    args = ap.parse_args()

    scorer = FilmScorer(args.model)
    if args.check:
        return check(scorer)
    raw = json.load(open(args.json)) if args.json else {k: v for k, v in vars(args).items() if v not in (None, [])}
    missing = [k for k in ("year", "runtime", "genres") if k not in raw]
    if missing:
        ap.error(f"missing {', '.join('--' + m for m in missing)}")
    try:
        report(scorer, raw)
    except ValueError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
