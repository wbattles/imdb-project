"""Predict rating categories with a saved model.

Examples:
    python predict.py                                  # final v2 model, first 10 films in the dataset
    python predict.py tt1375666 tt0816692              # specific films (IMDb IDs) from the dataset
    python predict.py --model models/v1_four_category_logreg.joblib tt1375666

Each film needs the columns the model was trained on. For the v2 models these are the career features built by
data/build_dataset.py, so the film must be in data/projectData_2026-12-15.csv (or a CSV built the same way).
"""
import argparse
import glob
import warnings

import joblib
import pandas as pd

from features import CATEGORIES, load_data

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tconst", nargs="*", help="IMDb title IDs (default: the first 10 films)")
    parser.add_argument("--model", help="saved model (default: the final v2 model trained on all films)")
    parser.add_argument("--data", default="data/projectData_2026-12-15.csv")
    args = parser.parse_args()

    path = args.model or sorted(glob.glob("models/v2_four_category_*_all_films.joblib"))[-1]
    model = joblib.load(path)
    df = load_data(args.data)
    films = df.loc[args.tconst] if args.tconst else df.head(10)

    proba = pd.DataFrame(model.predict_proba(films), index=films.index, columns=CATEGORIES)
    out = pd.DataFrame({"actual rating": films["averageRating"],
                        "predicted category": [CATEGORIES[i] for i in model.predict(films)]}).join(proba.round(2))
    print(f"model: {path}")
    print(out.to_string())


if __name__ == "__main__":
    main()
