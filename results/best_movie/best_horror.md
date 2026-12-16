# The statistically best possible movie (2027)

Constraints: must include Horror, excluding Documentary,Animation, people whose earlier films averaged at least 50,000 votes (mainstream). Model: `models/v2_four_category_logistic_regression_catboost_all_films.joblib`.

**Genres:** Horror  
**Runtime:** 150 minutes  

| Role | Person | Record before 2027 |
|---|---|---|
| director | Christopher Nolan (nm0634240) | 15 earlier films, avg 8.1; best known: The Dark Knight (2008, 9.1) |
| writer | Steve McQueen (nm2588606) | 6 earlier films, avg 7.1; best known: 12 Years a Slave (2013, 8.1) |
| writer | Martin McDonagh (nm1732981) | 5 earlier films, avg 7.8; best known: Three Billboards Outside Ebbing, Missouri (2017, 8.1) |
| cast | a newcomer | no earlier films |
| cast | a newcomer | no earlier films |
| cast | a newcomer | no earlier films |
| composer | Randy Newman (nm0005271) | 29 earlier films, avg 7.2; best known: Toy Story (1995, 8.3) |
| cinematographer | Trent Opaloch (nm1022001) | 7 earlier films, avg 7.7; best known: Avengers: Endgame (2019, 8.4) |
| editor | Alejandro G. Iñárritu (nm0327944) | 12 earlier films, avg 7.4; best known: The Revenant (2015, 8.0) |
| producer | Chaluve Gowda (nm13138131) | 5 earlier films, avg 7.8; best known: K.G.F: Chapter 2 (2022, 8.2) |
| producer | Jonathan Nolan (nm0634300) | 7 earlier films, avg 8.0; best known: The Dark Knight (2008, 9.1) |

| Category | Predicted probability |
|---|---|
| Terrible | 0.2% |
| Poor | 1.8% |
| Average | 18.1% |
| Excellent | 79.9% |

For comparison, the real film the model rates most likely Excellent is *Yi Yi* (2000, IMDb 8.1), at 96.5%; the average real film is at 16.6%.

**What each choice is worth.** P(Excellent) is 79.9% as designed; this is what it becomes when one part is replaced:

| Replace | P(Excellent) |
|---|---|
| everyone → newcomers (genres and runtime kept) | 44.7% |
| runtime → median (107 min) | 58.7% |
| director → newcomers with no earlier films | 69.9% |
| producer → newcomers with no earlier films | 70.8% |
| editor → newcomers with no earlier films | 73.7% |
| cinematographer → newcomers with no earlier films | 77.2% |
| writer → newcomers with no earlier films | 78.3% |
| composer → newcomers with no earlier films | 79.2% |
| cast → newcomers with no earlier films | 79.9% |
| genres → most common combination (Comedy, Drama, Romance) | 84.7% |

**Why an unknown cast?** In the data, films whose cast had no earlier movies are Excellent 40% of the time, against 17% overall. That is selection: a film with an unknown cast only reaches the dataset's 20,000 votes if it stands out (often an acclaimed international film). The model learned the pattern; it is not casting advice.

Search: started at 38.6% (the top-rated person for every slot), 12 improving swaps, finished at 79.9%.

This is the profile the model links most strongly to Excellent ratings, not a causal recipe. No real film has a whole crew from the very top of every list, so the probability is an extrapolation.
