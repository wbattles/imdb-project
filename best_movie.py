"""Search for the "statistically best possible movie": the realistic film the final v2 model rates most likely to be
Excellent (IMDb rating 7.5+).

What "realistic" means here:
  * genres: a genre combination used by at least --min-genre-films real films in the dataset;
  * runtime: between the 5th and 95th percentile of real films (about 1.5 to 2.5 hours);
  * people: real, living people credited in that kind of role (director, actor/actress, composer, ...) on an IMDb
    movie within the last --active-years years, with at least --min-films earlier movies (so one lucky film can't
    dominate). Every slot can also go to a newcomer with no earlier films;
  * --exclude also leaves out people more than half of whose earlier movies are in an excluded genre;
  * team size: the typical number of writers (2), cast (3) and producers (2); one director, composer,
    cinematographer and editor. Cast members are distinct; one person may hold several roles (e.g. writer-director).

Search: coordinate ascent. Start from the best-rated person for every slot, then repeatedly try every candidate for
one slot at a time (genres, runtime, each person, or a whole role of newcomers) and keep whichever raises P(Excellent)
most, until nothing improves. Runtime is searched in 5-minute steps between the 5th and 95th percentile.

This finds what the *model* associates with top ratings. It is not a causal recipe: no real film has an entire crew
drawn from the very top of every list, so the result is an extrapolation.

Examples:
    python best_movie.py                          # best film overall, released 2027
    python best_movie.py --genres Horror          # must include Horror
    python best_movie.py --exclude Documentary,Animation --out results/best_movie/live_action.md
    python best_movie.py --min-avg-votes 50000          # mainstream filmmakers only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import CATEGORIES, load_data
from predict_new_film import DATA_FILE, FilmScorer

SLOTS = {"director": 1, "writer": 2, "cast": 3, "composer": 1, "cinematographer": 1, "editor": 1, "producer": 2}
ACTIVITY = {"director": "director", "writer": "writer", "cast": "cast", "composer": "composer",
            "cinematographer": "cinematographer", "editor": "editor", "producer": "producer"}


def candidates(scorer: FilmScorer, role: str, year: int, args) -> list[str]:
    people = scorer.index.people
    col = f"last_{ACTIVITY[role]}"
    ok = people[col].notna() & (people[col] >= year - args.active_years) & people["deathYear"].isna()
    if "birthYear" in people:  # skip people who would be implausibly old
        ok &= ~(people["birthYear"].notna() & (year - people["birthYear"].fillna(0) > 90))
    excluded = set(args.exclude.split(",")) if args.exclude else set()
    pool = []
    for n in people.index[ok]:
        k, s, v = scorer.index.person_before(n, year)
        if k < args.min_films or (args.min_avg_votes > 0 and 10 ** (v / k) < args.min_avg_votes):
            continue
        # an excluded genre also excludes people whose careers are mostly in it (no Pixar crew on a live-action film)
        if excluded and scorer.index.genre_share_before(n, year, excluded) > 0.5:
            continue
        pool.append((n, (s + scorer.index.smoothing * scorer.index.mu) / (k + scorer.index.smoothing)))
    pool.sort(key=lambda t: -t[1])
    return [n for n, _ in pool[: args.top_k]] + [f"new:{role} newcomer {i + 1}" for i in range(SLOTS[role])]


def search(scorer: FilmScorer, args) -> tuple[dict, float, list]:
    films = load_data(DATA_FILE)
    combos = films["genres"].value_counts()
    combos = [g.split(",") for g, c in combos.items() if c >= args.min_genre_films]
    if args.genres:
        need = set(args.genres.split(","))
        combos = [c for c in combos if need <= set(c)]
    if args.exclude:
        drop = set(args.exclude.split(","))
        combos = [c for c in combos if not drop & set(c)]
    if not combos:
        raise SystemExit("No genre combination used by enough real films satisfies the genre constraints.")
    lo, hi = np.percentile(films["runtimeMinutes"], [5, 95])
    runtimes = list(range(int(np.ceil(lo / 5) * 5), int(hi) + 1, 5)) if args.runtime is None else [args.runtime]

    cand = {r: candidates(scorer, r, args.year, args) for r in SLOTS}
    spec = {"year": args.year, "runtime": runtimes[len(runtimes) // 2], "genres": combos[0]}
    for r, k in SLOTS.items():
        spec[r] = cand[r][:k]

    def score(specs):
        return scorer.proba(specs)[:, 3]

    best = score([spec])[0]
    history = [("start", best)]
    for sweep in range(args.max_sweeps):
        improved = False
        moves = [("genres", None), ("runtime", None)] + [(r, i) for r, k in SLOTS.items() for i in [*range(k), None]]
        for slot, i in moves:
            if slot == "genres":
                options = [dict(spec, genres=c) for c in combos]
            elif slot == "runtime":
                options = [dict(spec, runtime=t) for t in runtimes]
            elif i is None:  # whole role at once: all newcomers (one-at-a-time swaps can miss this)
                options = [dict(spec, **{slot: [f"new:{slot} newcomer {j + 1}" for j in range(SLOTS[slot])]})]
            else:
                taken = set(spec[slot][:i] + spec[slot][i + 1:])
                options = [dict(spec, **{slot: spec[slot][:i] + [n] + spec[slot][i + 1:]})
                           for n in cand[slot] if n not in taken]
            s = score(options)
            j = int(np.argmax(s))
            if s[j] > best + 1e-9:
                spec, best, improved = options[j], float(s[j]), True
                history.append((f"sweep {sweep + 1}: {slot}", best))
        if not improved:
            break
    return spec, best, history


def contributions(scorer: FilmScorer, spec: dict, args) -> list[tuple]:
    """P(Excellent) if one choice is swapped for a typical one (genres, runtime) or for newcomers (people)."""
    films = load_data(DATA_FILE)
    base = scorer.proba([spec])[0, 3]
    typical = dict(spec, runtime=float(films["runtimeMinutes"].median()),
                   genres=films["genres"].value_counts().index[0].split(","))
    rows = [("genres → most common combination (" + ", ".join(typical["genres"]) + ")",
             scorer.proba([dict(spec, genres=typical["genres"])])[0, 3]),
            (f"runtime → median ({typical['runtime']:.0f} min)",
             scorer.proba([dict(spec, runtime=typical["runtime"])])[0, 3])]
    for r in SLOTS:
        rows.append((f"{r} → newcomers with no earlier films",
                     scorer.proba([dict(spec, **{r: [f'new:{r}{i}' for i in range(SLOTS[r])]})])[0, 3]))
    everyone = dict(spec, **{r: [f"new:{r}{i}" for i in range(k)] for r, k in SLOTS.items()})
    rows.append(("everyone → newcomers (genres and runtime kept)", scorer.proba([everyone])[0, 3]))
    return rows


def write_report(scorer, spec, best, history, contrib, args) -> str:
    p = scorer.proba([spec])[0]
    films = load_data(DATA_FILE)
    real = scorer.model.predict_proba(films)[:, 3]
    top_real = films.iloc[int(np.argmax(real))]
    titles = scorer.index.titles
    top_title = titles.loc[top_real.name, "primaryTitle"] if titles is not None and top_real.name in titles.index \
        else top_real.name
    name = lambda n: (scorer.index.people.loc[n, "primaryName"] + f" ({n})" if n in scorer.index.people.index
                      else "a newcomer" if n.startswith("new:") else n)
    lines = [f"# The statistically best possible movie ({args.year})", ""]
    cons = []
    if args.genres:
        cons.append(f"must include {args.genres}")
    if args.exclude:
        cons.append(f"excluding {args.exclude}")
    if args.min_avg_votes > 0:
        cons.append(f"people whose earlier films averaged at least {args.min_avg_votes:,} votes (mainstream)")
    lines += [f"Constraints: {', '.join(cons) if cons else 'none beyond realism'}. Model: `{scorer.model_path}`.", "",
              f"**Genres:** {', '.join(spec['genres'])}  ", f"**Runtime:** {spec['runtime']:.0f} minutes  ", "",
              "| Role | Person | Record before " + str(args.year) + " |", "|---|---|---|"]
    for r in SLOTS:
        for n in spec[r]:
            lines.append(f"| {r} | {name(n)} | {scorer.index.career_summary(n, args.year, best_known=True)} |")
    lines += ["", "| Category | Predicted probability |", "|---|---|"]
    lines += [f"| {c} | {v:.1%} |" for c, v in zip(CATEGORIES, p)]
    lines += ["", f"For comparison, the real film the model rates most likely Excellent is *{top_title}* "
                  f"({int(top_real.startYear)}, IMDb {top_real.averageRating}), at {real.max():.1%}; "
                  f"the average real film is at {real.mean():.1%}.", "",
              f"**What each choice is worth.** P(Excellent) is {p[3]:.1%} as designed; this is what it becomes "
              "when one part is replaced:", "", "| Replace | P(Excellent) |", "|---|---|"]
    lines += [f"| {lab} | {v:.1%} |" for lab, v in sorted(contrib, key=lambda t: t[1])]
    cast_alt = next(v for lab, v in contrib if lab.startswith("cast"))
    if all(n.startswith("new:") for n in spec["cast"]):
        lines += ["", "**Why an unknown cast?** In the data, films whose cast had no earlier movies are Excellent 40% "
                      "of the time, against 17% overall. That is selection: a film with an unknown cast only reaches "
                      "the dataset's 20,000 votes if it stands out (often an acclaimed international film). The "
                      "model learned the pattern; it is not casting advice."]
    elif abs(cast_alt - p[3]) < 0.02:
        lines += ["", f"The cast hardly matters to the model here: an all-newcomer cast gives {cast_alt:.1%}. "
                      "The cast listed is the search's pick within that near-flat range, not a strong preference."]
    lines += ["", f"Search: started at {history[0][1]:.1%} (the top-rated person for every slot), "
                  f"{len(history) - 1} improving swaps, finished at {history[-1][1]:.1%}.", "",
              "This is the profile the model links most strongly to Excellent ratings, not a causal recipe. "
              "No real film has a whole crew from the very top of every list, so the probability is an "
              "extrapolation."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--genres", help="genres the film must include, comma-separated")
    ap.add_argument("--exclude", help="genres the film must not include, comma-separated")
    ap.add_argument("--runtime", type=int, help="fix the runtime (minutes)")
    ap.add_argument("--top-k", type=int, default=150, help="candidates per role (best-rated first)")
    ap.add_argument("--min-films", type=int, default=5, help="minimum earlier movies per person")
    ap.add_argument("--active-years", type=int, default=10, help="credited in the role within this many years")
    ap.add_argument("--min-avg-votes", type=int, default=0,
                    help="only people whose earlier films averaged at least this many votes, e.g. 50000 for "
                         "mainstream filmmakers (geometric mean)")
    ap.add_argument("--min-genre-films", type=int, default=10)
    ap.add_argument("--max-sweeps", type=int, default=5)
    ap.add_argument("--model")
    ap.add_argument("--out", help="write the report (Markdown) to this file")
    args = ap.parse_args()

    scorer = FilmScorer(args.model)
    spec, best, history = search(scorer, args)
    text = write_report(scorer, spec, best, history, contributions(scorer, spec, args), args)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(
            {**{k: v for k, v in spec.items()}, "p_excellent": best}, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
