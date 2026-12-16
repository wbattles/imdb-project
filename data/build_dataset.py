"""Build the project dataset from a fresh download of the IMDb non-commercial datasets.

Films kept (same filters as class-project/rawData/dataProcess.ipynb): at least 20,000 votes, released 2000 or
later, titleType == "movie", not adult, runtime/genre/director known, and an English-language title in title.akas.
One fix to the class project: "actor" is the first-billed *cast member* (actor, actress or self). The original
filter, (category != 'actor') | (category != 'actress') | ..., is always true, so it kept whoever had ordering == 1.

Columns
-------
Base (used by the v1 models): tconst, averageRating, numVotes, runtimeMinutes, genres, directors, writers, actor,
startYear.

Wider credits: cast (top 3 billed distinct cast members), composer, cinematographer, editor, producers (IDs, comma-separated).

Career features, ``career_<role>_*`` for role in director, writer, lead, cast, composer, cinematographer, editor,
producer. They describe the people credited in that role using only **movies released in earlier years** (strictly
before the film's startYear), drawn from the whole IMDb catalogue: every non-adult movie with at least
CAREER_MIN_VOTES votes, any release year, any role. They never use the film's own rating or any later film.
  Each person counts once per role, even when IMDb lists them twice (e.g. an actor in two parts).
  * ``_rating``  mean over the role's people of their smoothed mean rating on earlier movies,
                 (sum + m * mu) / (n + m), with m = SMOOTHING and mu = the catalogue mean rating
  * ``_films``   log(1 + mean number of earlier movies per person)
  * ``_votes``   mean log10(votes) of those earlier movies, a popularity signal (catalogue mean when there are none)
  * ``_people``  number of people credited in the role (cast, writer and producer only)
Caveat: ratings of earlier movies are today's ratings, not the ratings as they stood at the time.

Release breadth (sensitivity checks only): ``n_regions``, the number of distinct regions with a title in
title.akas. IMDb adds localised titles over time, so this partly reflects a film's later success.

Usage:
    python build_dataset.py RAW_DIR OUTPUT_CSV

RAW_DIR holds the .tsv.gz files from https://datasets.imdbws.com/ (title.basics, title.ratings, title.crew,
title.principals, title.akas, name.basics). Besides OUTPUT_CSV, the script writes the career index used to score
hypothetical films (careers.csv.gz, people.csv.gz, titles.csv.gz, careers.json) into the same folder; see careers.py. Data courtesy of IMDb (https://www.imdb.com), used under its non-commercial licence.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_VOTES = 20_000
MIN_YEAR = 2000
CAST = {"actor", "actress", "self"}
CAREER_MIN_VOTES = 1_000
SMOOTHING = 3.0
ROLES = ["director", "writer", "lead", "cast", "composer", "cinematographer", "editor", "producer"]
COUNT_ROLES = ["cast", "writer", "producer"]
NOT_A_CREDIT = {"archive_footage", "archive_sound"}


def read(raw: Path, name: str, usecols, keep=None, chunksize=2_000_000):
    """Read an IMDb TSV, optionally keeping only rows whose first column is in `keep`."""
    opts = dict(sep="\t", dtype=str, usecols=usecols, quoting=csv.QUOTE_NONE, na_filter=False)
    if keep is None:
        return pd.read_csv(raw / f"{name}.tsv.gz", **opts)
    key = usecols[0]
    parts = [c[c[key].isin(keep)] for c in pd.read_csv(raw / f"{name}.tsv.gz", chunksize=chunksize, **opts)]
    return pd.concat(parts, ignore_index=True)


def split_ids(s):
    return [] if s in ("", r"\N") else s.split(",")


def main(raw: Path, out: Path):
    steps = {}
    # ---- the career pool: every rated, non-adult movie with enough votes, any year ----------------------------
    ratings = read(raw, "title.ratings", ["tconst", "averageRating", "numVotes"])
    ratings["numVotes"] = ratings["numVotes"].astype(int)
    pool_ratings = ratings[ratings["numVotes"] >= CAREER_MIN_VOTES]
    basics = read(raw, "title.basics", ["tconst", "titleType", "primaryTitle", "isAdult", "startYear", "runtimeMinutes",
                                        "genres"], keep=set(pool_ratings["tconst"]))
    pool = pool_ratings.merge(basics, on="tconst")
    pool["startYear"] = pd.to_numeric(pool["startYear"], errors="coerce")
    pool = pool[(pool["titleType"] == "movie") & (pool["isAdult"] == "0") & pool["startYear"].notna()].copy()
    pool["rating"] = pool["averageRating"].astype(float)
    pool["log_votes"] = np.log10(pool["numVotes"])
    steps["career pool: movies with >= 1,000 votes, any year"] = len(pool)

    # ---- the project films (same filters as before) ----------------------------------------------------------
    df = pool[pool["numVotes"] >= MIN_VOTES]
    steps["movies with >= 20k votes"] = len(df)
    df = df[(df["startYear"] >= MIN_YEAR) & (df["runtimeMinutes"] != r"\N") & (df["genres"] != r"\N")]
    steps["2000+, runtime and genre known"] = len(df)
    ids = set(df["tconst"])

    crew = read(raw, "title.crew", ["tconst", "directors", "writers"], keep=set(pool["tconst"]))
    df = df.merge(crew, on="tconst")
    df = df[df["directors"] != r"\N"]
    steps["director known"] = len(df)

    principals = read(raw, "title.principals", ["tconst", "ordering", "nconst", "category"], keep=set(pool["tconst"]))
    principals["ordering"] = principals["ordering"].astype(int)
    principals = principals.sort_values(["tconst", "ordering"])
    film_principals = principals[principals["tconst"].isin(ids)]
    cast = film_principals[film_principals["category"].isin(CAST)]
    lead = cast.drop_duplicates("tconst")[["tconst", "nconst"]].rename(columns={"nconst": "actor"})
    df = df.merge(lead, on="tconst")
    steps["lead cast member known"] = len(df)

    akas = read(raw, "title.akas", ["titleId", "region", "language"], keep=ids)
    english = set(akas.loc[akas["language"] == "en", "titleId"])
    df = df[df["tconst"].isin(english)].copy()
    steps["has an English-language title (final)"] = len(df)
    df["startYear"] = df["startYear"].astype(int)

    # ---- wider credits ---------------------------------------------------------------------------------------
    def joined(frame):
        return frame.groupby("tconst")["nconst"].agg(",".join)

    top3 = cast.drop_duplicates(["tconst", "nconst"]).groupby("tconst").head(3)  # 3 distinct people
    credits_by_role = {
        "cast": joined(top3),
        "composer": joined(film_principals[film_principals["category"] == "composer"]),
        "cinematographer": joined(film_principals[film_principals["category"] == "cinematographer"]),
        "editor": joined(film_principals[film_principals["category"] == "editor"]),
        "producers": joined(film_principals[film_principals["category"] == "producer"]),
    }
    for col, series in credits_by_role.items():
        df[col] = df["tconst"].map(series).fillna(r"\N")

    # ---- career features: each credited person's record on movies from earlier years -------------------------
    role_cols = {"director": "directors", "writer": "writers", "lead": "actor", "cast": "cast",
                 "composer": "composer", "cinematographer": "cinematographer", "editor": "editor",
                 "producer": "producers"}
    queries = pd.concat([
        pd.DataFrame({"tconst": df["tconst"], "year": df["startYear"], "role": role,
                      "nconst": df[col].map(split_ids)}).explode("nconst").dropna(subset=["nconst"])
        for role, col in role_cols.items()], ignore_index=True).drop_duplicates(["tconst", "role", "nconst"])

    crew_by_role = {c[:-1]: crew[["tconst", c]].assign(nconst=crew[c].map(split_ids)).explode("nconst")[["tconst", "nconst"]]
                    for c in ("directors", "writers")}  # role "director" / "writer"
    crew_credits = pd.concat(crew_by_role.values())
    all_credits = pd.concat([principals.loc[~principals["category"].isin(NOT_A_CREDIT), ["tconst", "nconst"]],
                             crew_credits]).dropna().drop_duplicates()
    careers = all_credits.merge(pool[["tconst", "startYear", "rating", "log_votes"]], on="tconst")
    careers = careers[careers["nconst"].isin(set(queries["nconst"]))]

    hist = queries.merge(careers.rename(columns={"tconst": "prior", "startYear": "prior_year"}), on="nconst")
    hist = hist[hist["prior_year"] < hist["year"]]
    per_person = hist.groupby(["tconst", "role", "nconst"]).agg(
        n=("rating", "size"), sum_rating=("rating", "sum"), sum_votes=("log_votes", "sum")).reset_index()
    per_person = queries.merge(per_person, on=["tconst", "role", "nconst"], how="left").fillna(
        {"n": 0, "sum_rating": 0.0, "sum_votes": 0.0})

    mu, mu_votes = pool["rating"].mean(), pool["log_votes"].mean()
    per_person["smoothed"] = (per_person["sum_rating"] + SMOOTHING * mu) / (per_person["n"] + SMOOTHING)
    per_role = per_person.groupby(["tconst", "role"]).agg(
        rating=("smoothed", "mean"), films=("n", "mean"), people=("nconst", "size"),
        n_total=("n", "sum"), votes_total=("sum_votes", "sum")).reset_index()
    per_role["films"] = np.log1p(per_role["films"])
    per_role["votes"] = np.where(per_role["n_total"] > 0, per_role["votes_total"] / per_role["n_total"].clip(lower=1),
                                 mu_votes)
    wide = per_role.pivot(index="tconst", columns="role", values=["rating", "films", "votes", "people"])
    feats = pd.DataFrame(index=df["tconst"])
    for role in ROLES:
        feats[f"career_{role}_rating"] = wide[("rating", role)].reindex(feats.index).fillna(mu)
        feats[f"career_{role}_films"] = wide[("films", role)].reindex(feats.index).fillna(0.0)
        feats[f"career_{role}_votes"] = wide[("votes", role)].reindex(feats.index).fillna(mu_votes)
        if role in COUNT_ROLES:
            feats[f"career_{role}_people"] = wide[("people", role)].reindex(feats.index).fillna(0).astype(int)
    df = df.merge(feats.round(4).reset_index(), on="tconst")

    # ---- release breadth (sensitivity only) ------------------------------------------------------------------
    regions = akas[(akas["region"] != r"\N") & (akas["region"] != "")].groupby("titleId")["region"].nunique()
    df["n_regions"] = df["tconst"].map(regions).fillna(0).astype(int)

    base = ["tconst", "averageRating", "numVotes", "runtimeMinutes", "genres", "directors", "writers", "actor",
            "startYear"]
    extra = ["cast", "composer", "cinematographer", "editor", "producers"]
    df = df[base + extra + list(feats.columns) + ["n_regions"]].sort_values("tconst")
    df.to_csv(out, index=False)

    info = {"source": "https://datasets.imdbws.com/", "built_from": raw.name, "rows": len(df),
            "filter_steps": steps, "year_range": [int(df["startYear"].min()), int(df["startYear"].max())],
            "career_pool": {"min_votes": CAREER_MIN_VOTES, "movies": len(pool), "mean_rating": round(mu, 4),
                            "smoothing": SMOOTHING}}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))

    # ---- career index for scoring hypothetical films (see careers.py) ----------------------------------------
    index = all_credits.merge(pool[["tconst", "startYear", "rating", "log_votes"]], on="tconst")
    index["startYear"] = index["startYear"].astype(int)
    index = index[["nconst", "tconst", "startYear", "rating", "log_votes"]].sort_values(["nconst", "startYear", "tconst"])
    index.to_csv(out.parent / "careers.csv.gz", index=False, float_format="%.6g")

    role_of = {"actor": "cast", "actress": "cast", "self": "self", "composer": "composer",
               "cinematographer": "cinematographer", "editor": "editor", "producer": "producer",
               "director": "director", "writer": "writer"}
    role_credits = pd.concat([
        principals.assign(role=principals["category"].map(role_of)).dropna(subset=["role"])[["tconst", "nconst", "role"]],
        *[frame.assign(role=role) for role, frame in crew_by_role.items()]]).dropna()
    role_credits = role_credits.merge(pool[["tconst", "startYear"]], on="tconst")
    last = role_credits.groupby(["nconst", "role"])["startYear"].max().unstack().astype("Int64").add_prefix("last_")
    names = read(raw, "name.basics", ["nconst", "primaryName", "birthYear", "deathYear"], keep=set(index["nconst"]))
    people = (names.set_index("nconst").join(index.groupby("nconst").size().rename("n_credits")).join(last)
              .replace(r"\N", ""))
    people.reset_index().to_csv(out.parent / "people.csv.gz", index=False)
    pool[["tconst", "primaryTitle", "startYear", "rating", "numVotes", "genres"]].astype({"startYear": int}).sort_values(
        "tconst").to_csv(out.parent / "titles.csv.gz", index=False)
    (out.parent / "careers.json").write_text(json.dumps(
        {"built_from": raw.name, "min_votes": CAREER_MIN_VOTES, "smoothing": SMOOTHING, "mean_rating": mu,
         "mean_log_votes": mu_votes, "credits": len(index), "people": len(people)}, indent=2) + "\n")
    print(f"career index: {len(index):,} credits, {len(people):,} people")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
