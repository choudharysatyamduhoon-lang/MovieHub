def recommend_movies(title, movies_df, similarity_matrix, top_n=5):
    if title not in movies_df["title"].values:
        return []

    idx = movies_df[movies_df["title"] == title].index[0]

    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    top_movies = scores[1:top_n + 1]
    indices = [i[0] for i in top_movies]

    return movies_df["title"].iloc[indices].tolist()
