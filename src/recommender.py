from difflib import get_close_matches
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

DATA_DIR = Path(__file__).resolve().parent


def remove_year_from_title(title: str) -> str:
    return re.sub(r'\s*\(\d{4}\)\s*$', '', str(title)).strip()


def to_norm(title: str) -> str:
    return re.sub(r'\s+', ' ', str(title).strip().lower())


def load_data_and_model():
    movies = pd.read_csv(DATA_DIR / 'movies.csv')
    ratings = pd.read_csv(DATA_DIR / 'ratings.csv')
    df = movies.merge(ratings, on='movieId')
    df = df.drop(columns=['timestamp', 'userId', 'rating'])
    df = df.drop_duplicates(subset='movieId').copy()
    df['title'] = df['title'].apply(remove_year_from_title)
    df['genre'] = df['genres'].str.split('|')
    df = df.drop(columns='genres')
    df['title_norm'] = df['title'].apply(to_norm)

    tfidf_title = joblib.load(DATA_DIR / 'tfidf_title.pkl')
    tfidf_genre = joblib.load(DATA_DIR / 'tfidf_genre.pkl')
    nn = joblib.load(DATA_DIR / 'nn_model.pkl')

    index = pd.read_csv(DATA_DIR / 'titles_index.csv')
    df = index[['training_index', 'movieId']].merge(
        df, on='movieId', how='left', validate='one_to_one'
    ).sort_values('training_index').reset_index(drop=True)
    if df['title'].isna().any() or not np.array_equal(
        df['training_index'].to_numpy(), np.arange(len(df))
    ):
        raise ValueError('Urutan data tidak sesuai dengan indeks training.')

    X_title = tfidf_title.transform(df['title'])
    X_genre = tfidf_genre.transform(df['genre'].apply(' '.join))
    X = hstack([X_title, X_genre], format='csr')
    if X.shape != (nn.n_samples_fit_, nn.n_features_in_):
        raise ValueError('Dimensi fitur tidak sesuai dengan model.')

    norm_to_index = {title: i for i, title in enumerate(df['title_norm'])}
    return df, X, nn, norm_to_index


def recommend_movies(movie_title, num_recommendations, df, X, nn, norm_to_index):
    query = to_norm(movie_title)
    if query not in norm_to_index:
        matches = get_close_matches(query, norm_to_index.keys(), n=5, cutoff=0.6)
        suggestions = [df.iloc[norm_to_index[m]]['title'] for m in matches]
        return [], suggestions

    idx = norm_to_index[query]
    limit = min(len(df), num_recommendations + 50)
    while True:
        distances, indices = nn.kneighbors(X[idx], n_neighbors=limit)
        results = []
        seen = {query}
        for distance, i in zip(distances[0], indices[0]):
            row = df.iloc[i]
            if i == idx or row['title_norm'] in seen:
                continue
            seen.add(row['title_norm'])
            results.append((row['title'], float(np.clip(1 - distance, 0, 1))))
            if len(results) == num_recommendations:
                break
        if len(results) >= num_recommendations or limit == len(df):
            return results, []
        limit = min(len(df), limit * 2)
