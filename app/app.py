import sys
import os
import pickle
import re

# Add project root to Python path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from flask import Flask, jsonify, render_template, request

from src.data_preprocessing import preprocess_data
from src.feature_extraction import extract_features
from src.similarity_model import compute_similarity
from src.clustering import cluster_movies
from src.recommender import (
    recommend_by_genres,
    recommend_movies,
    resolve_movie_title,
    search_movies,
)
from src.online_search import get_online_movie_details, search_online_movies

app = Flask(__name__)

# -----------------------------
# Load and prepare model ONCE
# -----------------------------
movies = preprocess_data(
    os.path.join(BASE_DIR, "data", "raw", "movies.csv"),
    os.path.join(BASE_DIR, "data", "processed", "movies_cleaned.csv"),
)

tfidf_model_path = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
tfidf_matrix = extract_features(movies, tfidf_model_path)
with open(tfidf_model_path, "rb") as f:
    tfidf_vectorizer = pickle.load(f)

similarity_matrix = compute_similarity(
    tfidf_matrix,
    os.path.join(BASE_DIR, "models", "cosine_similarity.npy"),
)

movies["cluster"] = cluster_movies(
    tfidf_matrix,
    os.path.join(BASE_DIR, "models", "kmeans_model.pkl"),
)


def _normalize_title_key(title):
    return re.sub(r"\s*\(\d{4}\)$", "", (title or "").strip()).lower()


# -----------------------------
# Routes
# -----------------------------
@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    local_matches = search_movies(query, movies, limit=10 if query else None)
    for item in local_matches:
        item["source"] = "local"

    if len(query) < 2:
        return jsonify(local_matches)

    local_keys = {_normalize_title_key(m["title"]) for m in local_matches}
    online_matches = [
        item
        for item in search_online_movies(query, limit=8)
        if _normalize_title_key(item["title"]) not in local_keys
    ]
    return jsonify(local_matches + online_matches)


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    online_recommendations = []
    selected_movie = None
    online_movie = None
    search_query = ""
    error_message = None

    params = request.form if request.method == "POST" else request.args
    raw_query = params.get("movie")
    source = (params.get("source") or "").strip().lower()
    imdb_id = (params.get("imdb_id") or "").strip() or None
    tmdb_id = (params.get("tmdb_id") or "").strip() or None

    if raw_query is not None:
        search_query = raw_query.strip()
        if not search_query:
            error_message = "Please enter a movie name to search."
        else:
            local_title = None if source == "online" else resolve_movie_title(search_query, movies)
            if local_title:
                selected_movie = local_title
                recommendations = recommend_movies(
                    selected_movie,
                    movies,
                    similarity_matrix,
                )
                search_query = selected_movie
            else:
                online_movie = get_online_movie_details(
                    search_query, imdb_id=imdb_id, tmdb_id=tmdb_id
                )
                if online_movie:
                    selected_movie = online_movie["title"]
                    search_query = selected_movie
                    recommendations = recommend_by_genres(
                        online_movie.get("genres_text", ""),
                        movies,
                        tfidf_vectorizer,
                        tfidf_matrix,
                        top_n=5,
                    )
                    online_recommendations = online_movie.get(
                        "online_recommendations", []
                    )
                else:
                    error_message = (
                        f'No movie found matching "{search_query}" locally or online. '
                        "Check your spelling or internet connection and try again."
                    )

    return render_template(
        "index.html",
        movies=sorted(movies["title"].tolist()),
        recommendations=recommendations,
        online_recommendations=online_recommendations,
        selected_movie=selected_movie,
        online_movie=online_movie,
        search_query=search_query,
        error_message=error_message,
    )


if __name__ == "__main__":
    app.run(debug=True)
