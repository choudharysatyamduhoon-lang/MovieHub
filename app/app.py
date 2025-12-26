import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, render_template, request

from src.data_preprocessing import preprocess_data
from src.feature_extraction import extract_features
from src.similarity_model import compute_similarity
from src.clustering import cluster_movies
from src.recommender import recommend_movies

import pandas as pd

app = Flask(__name__)

# -----------------------------
# Load and prepare model ONCE
# -----------------------------
movies = preprocess_data(
    "data/raw/movies.csv",
    "data/processed/movies_cleaned.csv"
)

tfidf_matrix = extract_features(
    movies,
    "models/tfidf_vectorizer.pkl"
)

similarity_matrix = compute_similarity(
    tfidf_matrix,
    "models/cosine_similarity.npy"
)

movies["cluster"] = cluster_movies(
    tfidf_matrix,
    "models/kmeans_model.pkl"
)

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    selected_movie = None

    if request.method == "POST":
        selected_movie = request.form.get("movie")

        recommendations = recommend_movies(
            selected_movie,
            movies,
            similarity_matrix
        )

    return render_template(
        "index.html",
        movies=sorted(movies["title"].tolist()),
        recommendations=recommendations,
        selected_movie=selected_movie
    )


if __name__ == "__main__":
    app.run(debug=True)
