import pandas as pd

from data_preprocessing import preprocess_data
from feature_extraction import extract_features
from similarity_model import compute_similarity
from clustering import cluster_movies
from recommender import recommend_movies


def main():
    print("🚀 Movie Recommendation System Started")

    # 1. Preprocess data
    movies = preprocess_data(
        "data/raw/movies.csv",
        "data/processed/movies_cleaned.csv"
    )

    # 2. Feature extraction
    tfidf_matrix = extract_features(
        movies,
        "models/tfidf_vectorizer.pkl"
    )

    # 3. Similarity computation
    similarity_matrix = compute_similarity(
        tfidf_matrix,
        "models/cosine_similarity.npy"
    )

    # 4. Clustering
    movies["cluster"] = cluster_movies(
        tfidf_matrix,
        "models/kmeans_model.pkl"
    )

    # 5. Recommendation
    movie_name = "3 Idiots (2009)"
    recommendations = recommend_movies(
        movie_name,
        movies,
        similarity_matrix
    )

    print(f"\n🎬 Recommendations for: {movie_name}")
    for i, movie in enumerate(recommendations, start=1):
        print(f"{i}. {movie}")

    # Save output
    with open("results/sample_recommendations.txt", "w") as f:
        f.write(f"Input Movie: {movie_name}\n\nRecommended Movies:\n")
        for movie in recommendations:
            f.write(movie + "\n")

    print("\n✅ Project executed successfully!")


if __name__ == "__main__":
    main()
