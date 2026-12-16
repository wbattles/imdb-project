# Predicting IMDb rating categories

This project predicts which rating category a film will fall into, as accurately as possible, using only
information available **before release**. It is built on the IMDb public datasets, downloaded 2026-12-15.

| Category | IMDb rating | Share of films |
|---|---|---|
| Terrible | 0 – 3.5 | 1.0% |
| Poor | 3.6 – 5.8 | 20.2% |
| Average | 5.9 – 7.4 | 62.1% |
| Excellent | 7.5 – 10 | 16.6% |

There are two versions. **v2** is the current one. **v1** came first; its final model is kept, saved in `models/`,
and included in every comparison. The original class project is unchanged in [`class-project/`](class-project/).

## Headline results

The fair test is **films released 2023–2026**, with models trained only on films up to 2022. That is the real
situation of predicting a film before its rating exists.

**New:** describe a film that doesn't exist yet and get its predicted category
([`predict_new_film.py`](predict_new_film.py)), or search for the **statistically best possible movie**
([`best_movie.py`](best_movie.py)). See [section 2](#2-hypothetical-films-and-the-statistically-best-possible-movie).

| Model | Accuracy on 2023–2026 films [95% CI] | Gain over always "Average" [95% CI] |
|---|---|---|
| Always "Average" (baseline) | 61.5% | — |
| v1 final model | 62.4% [58.8%, 65.8%] | +0.9 pts [−1.8, +3.7]: not distinguishable from the baseline |
| **v2 final model: logistic regression + CatBoost** | **68.3%** [64.8%, 71.7%] | **+6.8 pts** [+4.1, +9.7] |

**v2 beats v1 on these films by +5.9 points** (paired 95% CI +3.0 to +8.6).

On the random 80/20 split behind v1's reported 67.1%, v2 scores 68.9%. That gain (+1.8 pts, CI −0.5 to +3.8) is
not significant. **The random split flatters v1:** it lets v1 learn about a director or actor from their *later*
films. With only earlier films to go on, as in real use, v1 barely beats always answering "Average".

## Repository layout

| Path | What it is |
|---|---|
| [`analysis.ipynb`](analysis.ipynb) | **v2: the main analysis** (executed, with outputs) |
| [`analysis_v1.ipynb`](analysis_v1.ipynb) | v1 four-category analysis |
| [`excellent_vs_not.ipynb`](excellent_vs_not.ipynb) | v1 yes/no version (Excellent or not), plus predicting the rating as a number |
| [`features.py`](features.py) | Feature engineering and model wrappers shared by all notebooks |
| [`predict.py`](predict.py) | Predict categories for films in the dataset with a saved model |
| [`predict_new_film.py`](predict_new_film.py) | Predict the category of a hypothetical film from its year, runtime, genres and people |
| [`best_movie.py`](best_movie.py) | Search for the film the model rates most likely to be Excellent |
| [`careers.py`](careers.py) | Looks up any person's record from IMDb's catalogue, for hypothetical films |
| [`models/`](models/) | Saved models (v1 and v2) and `model_info.json`, which describes each one |
| [`data/`](data/) | The dataset, its build log, the career index (`careers.csv.gz`, `people.csv.gz`, `titles.csv.gz`), and `build_dataset.py`, which rebuilds all of it from IMDb's files |
| [`results/v2/`](results/v2/), [`results/v1/`](results/v1/), [`results/excellent/`](results/excellent/) | Tables and figures from each notebook |
| [`results/best_movie/`](results/best_movie/) | The best-possible-movie reports |
| [`requirements.txt`](requirements.txt) | Package versions used |
| [`class-project/`](class-project/) | The original class project (notebooks, March 2023 data, paper), unchanged |

**Reproducing the results:**
1. `pip install -r requirements.txt`
2. `jupyter nbconvert --to notebook --execute --inplace analysis.ipynb analysis_v1.ipynb excellent_vs_not.ipynb`

Each notebook takes about 4–6 minutes. Every step is seeded (`random_state=102`), so the numbers reproduce exactly.

### Using the saved models

```
python predict.py tt1375666 tt0816692                      # final v2 model (trained on all films)
python predict.py --model models/v1_four_category_logreg.joblib tt1375666
```

```
            actual rating predicted category  Terrible  Poor  Average  Excellent
tt1375666             8.8          Excellent       0.0  0.01     0.21       0.78
tt0816692             8.7          Excellent       0.0  0.01     0.19       0.80
```

The saved models:

| File | Model | Trained on | Accuracy |
|---|---|---|---|
| `v2_four_category_logistic_regression_catboost_all_films.joblib` | **v2 final** | all 5,992 films | — (use this one for predictions) |
| `v2_four_category_logistic_regression_catboost_train2000-2022.joblib` | v2 final | films 2000–2022 | 68.3% on 2023–26 films |
| `v1_four_category_logreg.joblib` | v1 final, four categories | random 80% | 67.1% on its random 20% |
| `v1_excellent_logreg.joblib` | v1 final, Excellent or not | random 80% | 86.5% on its random 20% |

The v2 models need the career columns that `data/build_dataset.py` computes. For films outside the dataset,
including ones that don't exist, use `predict_new_film.py`, which computes them the same way.

---

## 1. v2: what changed and what it achieved

### What's new

1. **Career records from earlier films.** For each director, writer, lead and top-3 cast member, composer,
   cinematographer, editor and producer, the build script looks up their record across the *whole* IMDb
   catalogue: 49,753 movies with at least 1,000 votes, from any year. Only movies released **before** the film's
   year count. It computes:
   - their average rating, pulled toward the catalogue average when they have few films;
   - how many films they've made;
   - how popular those films were.

   v1 only knew people through other films in this dataset, including later ones. For example, *In the Mood for
   Love* (2000) gets Wong Kar-wai's six pre-2000 films (average 7.4, smoothed to 7.01). It gets nothing from 2000
   onward.
2. **Release year** as an input.
3. **New models.** CatBoost (gradient boosting), an ordinal logit that treats Terrible < Poor < Average <
   Excellent as ordered, and a blend that averages logistic regression's and CatBoost's probabilities.
4. **A time-based test.** Models train on 2000–2022 and are tested on 2023–2026. The final model was chosen before
   the test set was used, by predicting each of 2019–2022 from only the years before it.

### Choosing the final model

| Model | Validation accuracy (2019–2022, each year predicted from earlier years) | Test accuracy (2023–2026) |
|---|---|---|
| Always "Average" | 61.7% | 61.5% |
| v1 final model | 62.6% | 62.4% |
| **Logistic regression + CatBoost** | **66.6%** | **68.3%** |
| Logistic regression | 65.7% | 68.2% |
| Ordinal logit | 65.6% | 67.3% |
| CatBoost | 65.6% | 67.3% |

![Accuracy by model](results/v2/figures/accuracy_by_model.png)

**The blend ranked first in validation, so it is the final model.** All four v2 models are within about one point
of each other, and each clearly beats both v1 and the baseline.

**Treating the categories as ordered (the ordinal logit) did not help accuracy.** I had suggested an ordinal
mixed-effects model. The career features already do the "pull small samples toward average" job that the mixed
effects would do, and fitting separate effects for thousands of people isn't practical here. So I tested the ordinal
part on its own.

### What made the difference

Validation accuracy (2019–2022) as inputs are added to the final model:

| Inputs | Accuracy |
|---|---|
| Always "Average" (reference) | 61.7% |
| Runtime + genres | 63.1% |
| + release year | 63.1% |
| + director, writer and lead-actor careers | 65.6% |
| **+ top-3 cast, composer, cinematographer, editor and producer careers (final model)** | **66.6%** |
| + release breadth, the number of countries with a localised title (not used) | 66.8% |
| v1 final model (reference) | 62.6% |

- **The career records are the gain:** +3.5 points on top of runtime and genres. Most of it comes from director,
  writer and lead.
- **Release year adds nothing.**
- **Release breadth adds only 0.2 points,** well within noise, so it was left out. It was also questionable, since
  IMDb adds localised titles as a film succeeds.

![Permutation importance](results/v2/figures/permutation_importance.png)

**Accuracy lost when each input group is scrambled on the test films:** runtime and genres matter most, then the
cast's careers, then producers, editor and composer. Individual crew roles look small partly because they overlap:
a good director tends to work with a good editor, so scrambling one leaves the other to carry the signal.

### What the final model gets right and wrong (2023–2026 films)

The model gets 522 of 764 films right (68.3%). Only 1.6% are badly wrong (two or more categories off).

![Confusion matrix](results/v2/figures/confusion_matrix.png)

| Category | Films | Times predicted | Precision (predictions that are right) | Recall (films found) |
|---|---|---|---|---|
| Terrible | 9 | 4 | 25% | 11% |
| Poor | 183 | 67 | 69% | 25% |
| Average | 470 | 627 | 69% | 92% |
| Excellent | 102 | 66 | 65% | 42% |

- **When it predicts Poor or Excellent, it is right about two times in three.**
- **It plays safe.** Maximising accuracy means calling a film Average unless the evidence clearly points elsewhere.
  So most Poor films (70%) and most Excellent films (58%) are called Average.
- **It finds 42% of Excellent films,** and correctly identified one of the nine Terrible films.

### How many films fall in each category

Counting predictions over-states Average (82%, vs 62% actual). Adding up the model's probabilities gives a far
better estimate of the spread:

| Category | Actual (2023–26) | Share of predictions | Expected from probabilities |
|---|---|---|---|
| Terrible | 1.2% | 0.5% | 1.3% |
| Poor | 24.0% | 8.8% | 20.1% |
| Average | 61.5% | 82.1% | 63.9% |
| Excellent | 13.4% | 8.6% | 14.8% |

The probability estimate misses Poor by about 4 points. Recent films are rated lower than older ones: 24% Poor in
2023–26 vs 20% before, and the model only knows the past. So treat category totals for future years as rough.

## 2. Hypothetical films and the statistically best possible movie

### Predicting a film that doesn't exist

Describe a film by its release year, runtime, genres and the people making it:

```
python predict_new_film.py --title "Nolan's next film" --year 2027 --runtime 150 --genres Drama,History,Thriller \
    --director "Christopher Nolan" --writer "Christopher Nolan" \
    --cast "Cillian Murphy" "Emily Blunt" "Matt Damon" --composer "Ludwig Göransson" \
    --cinematographer "Hoyte van Hoytema" --editor "Jennifer Lame" --producer "Emma Thomas"
```

```
           role             given                       matched        record before 2027
       director Christopher Nolan Christopher Nolan [nm0634240] 15 earlier films, avg 8.1
           cast    Cillian Murphy    Cillian Murphy [nm0614165] 34 earlier films, avg 6.8
           ...
Predicted category: Excellent
  Terrible     0.1%
  Poor         0.8%
  Average     25.8%  ██████████
  Excellent   73.3%  █████████████████████████████
```

- **People** can be given by name, by IMDb ID (`nm0634240`), or as `new:Any Name` for a newcomer with no earlier
  films. The first `--cast` name is the lead; up to three cast members count. `--writer` and `--producer` take
  several names.
- **Names:** if several people share a name, the most-credited one who has worked in that role is used. The
  matched IMDb ID is printed so you can check. Misspelt names get suggestions ("Christoper Nolan" suggests
  Christopher Nolan).
- **Records** come from each person's movies released **before** the film's year, exactly as for training films.
- **Batch input:** `--json film.json` takes the same fields (`{"year": 2027, "runtime": 120, "genres": "Horror",
  "director": "...", ...}`). From Python, use `FilmScorer` and `report()`.
- **Checked against real films:** `python predict_new_film.py --check` rebuilds 500 real films from their people
  through this route. It gives the same predicted category for 100% of them. Probabilities differ by at most 0.0002,
  from rounding in the stored index.

For contrast, a first-time team making an 88-minute horror film gets Average (70%), with 10.5% Excellent.

### The statistically best possible movie

[`best_movie.py`](best_movie.py) searches for the realistic 2027 film the model rates most likely to be Excellent.
"Realistic" means:
- a genre combination that at least 10 real films have;
- a runtime between the 5th and 95th percentile of real films (86–154 minutes);
- real, living people credited in each role within the last 10 years, each with at least 5 earlier movies, or
  newcomers;
- a typical team size: one director, composer, cinematographer and editor, two writers, three cast and two
  producers.

It starts from the top-rated person for every slot, then repeatedly swaps one slot at a time (genres, runtime, one
person, or a whole role of newcomers) while P(Excellent) improves.

| Scenario | Genres | P(Excellent) | Director | Report |
|---|---|---|---|---|
| No limits | Documentary | 98.8% | Brett Harvey | [overall](results/best_movie/overall.md) |
| **Mainstream live action** | Drama, War | **92.5%** | Christopher Nolan | [mainstream_live_action](results/best_movie/mainstream_live_action.md) |
| Comedy | Comedy, Drama | 90.1% | Christopher Nolan | [best_comedy](results/best_movie/best_comedy.md) |
| Action | Action, Drama | 89.4% | Christopher Nolan | [best_action](results/best_movie/best_action.md) |
| Sci-fi | Drama, Sci-Fi, Thriller | 88.8% | Christopher Nolan | [best_scifi](results/best_movie/best_scifi.md) |
| Horror | Horror | 79.9% | Christopher Nolan | [best_horror](results/best_movie/best_horror.md) |

For scale: the average real film scores 16.6%. The highest real film is *Yi Yi* (2000, IMDb 8.1) at 96.5%.

**The mainstream winner.** "Mainstream" means people whose earlier films averaged at least 50,000 votes; this
scenario also excludes documentaries, animation, and people who mostly work in them. The film is a 150-minute war
drama with:
- **director:** Christopher Nolan;
- **writers:** Steve McQueen and Martin McDonagh;
- **cast:** three unknowns;
- **music:** Justin Hurwitz;
- **cinematography:** Trent Opaloch;
- **editing:** Jim Helton;
- **producers:** Chaluve Gowda (*K.G.F: Chapter 2*) and Martin McDonagh.

What the searches show:
- **With no limits, the model's ideal is a 2½-hour documentary.** Its crew comes from concert films (members of
  BTS), regional Indian cinema and cult documentaries. These films have small, devoted voter bases and IMDb ratings
  of 8–9. That is a real feature of IMDb ratings, but it isn't a movie anyone would plan.
- **Longer is always better to this model.** Every scenario uses 150 minutes, the top of the allowed range. In
  the horror film, cutting to the median 107 minutes drops P(Excellent) from 80% to 59%. Long films in the data are
  mostly prestige dramas and epics, which rate well.
- **The director and producers matter most.** Swapping either for newcomers costs the most, after runtime and
  genre.
- **The cast barely matters, and an unknown cast scores best.** In the data, films whose cast had no earlier movies
  are Excellent 40% of the time, against 17% overall. That is selection: a film with an unknown cast only reaches
  the dataset's 20,000 votes if it stands out, often as an acclaimed international film. The model learned the
  pattern; it is not casting advice.
- **Horror has the lowest ceiling.** Even with a top crew, it peaks at 80%.

**Caveats.** This is the profile the model links most strongly with Excellent ratings, not a recipe. No real film
has a whole crew drawn from the top of every list, so these probabilities are extrapolations. The search also finds
the model's blind spots on purpose, as the documentary and unknown-cast results show. Credits are IMDb's as
recorded: "writer" includes source-material credits, and some people (Martin McDonagh, Christopher Nolan) fill more
than one role.

Options: `--genres Horror` (must include), `--exclude Documentary,Animation`, `--min-avg-votes 50000` (mainstream
people only), `--year`, `--runtime`, `--active-years`, `--min-films`, and `--out` to save the report.

## 3. v1 results (kept for reference)

**Four categories (`analysis_v1.ipynb`).**
- **Model:** multinomial logistic regression on runtime, genres, and director, writer and lead actor (each person
  summarised by their average rating on other training films).
- **Random 80/20 split:** 67.1% [64.5%, 69.7%], vs 62.1% for always "Average".
- **Future films:** 62.4%, against a 61.5% baseline (see above).
- **Other approaches tried in v1:** random forest and gradient boosting tied with it. Predicting the rating and then
  binning it was slightly worse.

**Excellent or not (`excellent_vs_not.ipynb`).**
- **Model:** logistic regression, 86.5% [84.6%, 88.4%] on a random 20% split, vs 83.4% for always "not Excellent"
  (+3.1 pts [+1.4, +4.8]).
- **Calls are reliable, coverage is low:** when it calls a film Excellent it is right 67% of the time, but it finds
  only 37% of Excellent films.
- **Comparison with the class project:** the class project's own four models, re-run on this data, reach
  83.8–85.5%.

**Predicting the rating as a number (`excellent_vs_not.ipynb`, section 8).**
- **Typical error:** about 0.57 points (RMSE 0.79, R² 0.38).
- **Within ±0.5 points:** 57% of films, vs 42% when predicting the average for every film.

These v1 numbers come from random splits and v1 features, so like v1's four-category result they are likely
optimistic for new releases.

## 4. Method

**Data.** `data/build_dataset.py` rebuilds the dataset from IMDb's public files (<https://datasets.imdbws.com/>).
It keeps films that meet all of these:
- at least 20,000 votes
- released 2000 or later
- a feature film, not adult
- runtime, genre and director known
- at least one English-language title

That gives 5,992 films. Vote counts are never used as a predictor, because they are only known after release. The
v1 columns are unchanged from the earlier build; v2 only adds columns. The script's docstring defines every column.

**Checks.** The career columns were recomputed independently from the career index for every film: all 161,784
values match. That cross-check found one bug in the first v2 build, now fixed: an actor credited twice in a
film's top billing had their record counted twice (452 films affected). All v2 numbers here come from the corrected
data; the fix moved test accuracy from 67.9% to 68.3%.

**v2 inputs (52 numbers per film):**
- log runtime
- 22 genre flags plus a genre count
- release year
- 27 career features (8 roles × rating, films, popularity, plus head counts for cast, writers and producers)

None are learned from the training labels, so nothing can leak across validation folds.

**Tuning.** Hyper-parameters are tuned by 5-fold CV on the training years, on log-loss. That gives calibrated
probabilities, and picking the most probable category from calibrated probabilities is the most accurate rule.

**Uncertainty.** 95% intervals come from 2,000 bootstrap resamples of the test films. Model-vs-model comparisons
use paired resamples.

## 5. What was wrong with the class project

1. **It did not predict the four categories.** The paper describes four categories, but every model predicted only
   Excellent-or-not (`y = bin_Excellent`).
2. **No baseline.** All models scored about 84%, but answering "not Excellent" every time scores 82–83% on the same
   data. The models were barely better than that, and the paper did not say so.
3. **RMSE was the wrong measure.** It was calculated on 0/1 predictions, where it is just √(error rate), the accuracy
   number again. The logistic-regression notebook also printed a "Mean Error" of 1.06, which is impossible for 0/1
   data.
4. **Director and actor features that couldn't generalise.** ~4,300 one-hot columns, mostly for people with a single
   film, built on the full data before the train/test split.
5. **Models mismatched to the data.** Naive Bayes treated runtime minutes as word counts. Logistic regression ran on
   unscaled features with no tuning.
6. **One unstratified split, no uncertainty.** The models differed by about 0.01 in RMSE, which is far inside the
   noise. So "random forest is best" wasn't supported.
7. **Other details:**
   - the bagging grid search was unseeded and its result was refit with a typo (`n_estimators=1008`);
   - the writers column was dropped;
   - the lead-actor filter, `(category != 'actor') | (category != 'actress') | ...`, is always true, so it did
     nothing.

## 6. Limitations and next steps

- **Hypothetical films are only as current as the download.** A person's record uses their films up to
  2026-12-15, and the newest of those ratings are still settling.
- **Earlier films' ratings are today's ratings,** not the ratings at the time. Old ratings drift little, but a
  little hindsight remains.
- **Recent films are rated lower** (more Poor films in 2023–26), and recent ratings are still settling as votes
  arrive.
- **Terrible stays nearly unpredictable.** There are only 62 such films, 9 of them in the test years.
- **The remaining ceiling is information.** Four different v2 models land within a point of each other. Further
  gains would need data IMDb doesn't have, such as budget, studio, marketing or critic reviews.
- **Licence.** IMDb data is for personal and non-commercial use only.
