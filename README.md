# Movie Recommendation System

A Streamlit app that explores collaborative filtering with the MovieLens 100K ratings dataset. It uses a Singular Value Decomposition (SVD) model to recommend films for a selected user and find films with similar learned item representations.

## Features

- Train an SVD collaborative-filtering model from MovieLens ratings.
- Show highly rated films for a selected MovieLens user.
- Recommend five unseen films using predicted ratings.
- Search for a film title with approximate text matching.
- Find similar films using cosine similarity between SVD item factors.
- Download and extract MovieLens 100K automatically on the first run.

## How it works

1. The app downloads and loads the MovieLens 100K ratings and movie metadata.
2. Ratings are split into training and holdout sets (80/20).
3. The SVD model is fitted on the training data.
4. Predicted ratings are used to rank films the selected user has not rated.
5. Item factors from the trained model are compared with cosine similarity to show similar films.

This repository is a learning project. It does not currently report recommendation-quality metrics, so the predicted scores should be treated as demonstrations rather than a validated production recommender.

## Tech stack

- Python
- Streamlit
- pandas and NumPy
- Surprise (scikit-surprise)
- MovieLens 100K

## Run locally

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/roony97/filmrekommendation.git
cd filmrekommendation
python -m venv .venv
```

Activate the environment, then install the dependencies and start the app:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run film_app.py
```

**macOS / Linux**
```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run film_app.py
```

On first launch, the app downloads the MovieLens 100K dataset from GroupLens and extracts it next to film_app.py. An internet connection is needed for this first download.

## Dataset

MovieLens 100K is provided by GroupLens Research at the University of Minnesota. See the [MovieLens dataset page](https://grouplens.org/datasets/movielens/100k/) for details and usage terms.

## Project structure

```text
filmrekommendation/
├── film_app.py
├── requirements.txt
└── README.md
```
