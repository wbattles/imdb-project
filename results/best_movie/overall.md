# The statistically best possible movie (2027)

Constraints: none beyond realism. Model: `models/v2_four_category_logistic_regression_catboost_all_films.joblib`.

**Genres:** Documentary  
**Runtime:** 150 minutes  

| Role | Person | Record before 2027 |
|---|---|---|
| director | Brett Harvey (nm1622441) | 5 earlier films, avg 7.8; best known: The Union: The Business Behind Getting High (2007, 8.1) |
| writer | Jass Grewal (nm7556828) | 5 earlier films, avg 8.0; best known: Bambukat 2 (2026, 7.9) |
| writer | a newcomer | no earlier films |
| cast | Parminder Gill (nm5161825) | 5 earlier films, avg 8.3; best known: Zakhma Toh Chardikala Tak (2026, 9.1) |
| cast | SUGA (nm7867358) | 8 earlier films, avg 8.5; best known: BTS: Permission to Dance on Stage - LA (2022, 8.5) |
| cast | Jimin (nm8062274) | 8 earlier films, avg 8.5; best known: BTS: Permission to Dance on Stage - LA (2022, 8.5) |
| composer | Vishwajeet Joshi (nm7096836) | 5 earlier films, avg 8.0; best known: Sarsenapati Hambirrao (2022, 8.9) |
| cinematographer | Sri Crazy Mindz (nm5876688) | 6 earlier films, avg 7.8; best known: Uppi 2 (2015, 7.8) |
| editor | Sachin Ravi (nm6142898) | 5 earlier films, avg 8.0; best known: Ulidavaru Kandanthe (2014, 8.3) |
| producer | Anjali Menon (nm3250747) | 5 earlier films, avg 7.9; best known: Bangalore Days (2014, 8.3) |
| producer | Mari Selvaraj (nm6041683) | 5 earlier films, avg 7.7; best known: Karnan (2021, 8.0) |

| Category | Predicted probability |
|---|---|
| Terrible | 0.0% |
| Poor | 0.1% |
| Average | 1.0% |
| Excellent | 98.8% |

For comparison, the real film the model rates most likely Excellent is *Yi Yi* (2000, IMDb 8.1), at 96.5%; the average real film is at 16.6%.

**What each choice is worth.** P(Excellent) is 98.8% as designed; this is what it becomes when one part is replaced:

| Replace | P(Excellent) |
|---|---|
| everyone → newcomers (genres and runtime kept) | 83.1% |
| genres → most common combination (Comedy, Drama, Romance) | 96.9% |
| runtime → median (107 min) | 97.1% |
| cast → newcomers with no earlier films | 97.4% |
| producer → newcomers with no earlier films | 97.9% |
| editor → newcomers with no earlier films | 97.9% |
| cinematographer → newcomers with no earlier films | 98.3% |
| composer → newcomers with no earlier films | 98.6% |
| writer → newcomers with no earlier films | 98.7% |
| director → newcomers with no earlier films | 98.8% |

The cast hardly matters to the model here: an all-newcomer cast gives 97.4%. The cast listed is the search's pick within that near-flat range, not a strong preference.

Search: started at 86.7% (the top-rated person for every slot), 23 improving swaps, finished at 98.8%.

This is the profile the model links most strongly to Excellent ratings, not a causal recipe. No real film has a whole crew from the very top of every list, so the probability is an extrapolation.
