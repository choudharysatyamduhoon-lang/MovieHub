from sklearn.metrics.pairwise import cosine_similarity


def search_movies(query, movies_df, limit=15):
    """Return movie dicts matching query by title (prefix matches first, then substring)."""
    q = (query or "").strip().lower()
    records = movies_df[["title", "genres"]].to_dict(orient="records")
    if not q:
        ordered = sorted(records, key=lambda m: m["title"].lower())
        return ordered[:limit] if limit is not None else ordered

    starts_with = [m for m in records if m["title"].lower().startswith(q)]
    contains = [
        m for m in records
        if q in m["title"].lower() and not m["title"].lower().startswith(q)
    ]
    starts_with.sort(key=lambda m: m["title"].lower())
    contains.sort(key=lambda m: m["title"].lower())
    combined = starts_with + contains
    return combined[:limit] if limit is not None else combined


def resolve_movie_title(query, movies_df):
    """Resolve exact, case-insensitive, or partial movie title query to a canonical title."""
    cleaned = (query or "").strip()
    if not cleaned:
        return None

    titles = movies_df["title"].tolist()
    if cleaned in titles:
        return cleaned

    lower_query = cleaned.lower()
    for title in titles:
        if title.lower() == lower_query:
            return title

    matches = search_movies(cleaned, movies_df, limit=1)
    return matches[0]["title"] if matches else None


def recommend_by_genres(genres_text, movies_df, tfidf_vectorizer, tfidf_matrix, top_n=5):
    """Recommend local dataset movies matching a free-text genre string via TF-IDF cosine similarity."""
    cleaned = (genres_text or "").strip()
    if not cleaned or tfidf_vectorizer is None:
        return []

    query_vec = tfidf_vectorizer.transform([cleaned])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    ranked = sorted(
        ((idx, float(score)) for idx, score in enumerate(scores) if score > 0),
        key=lambda x: x[1],
        reverse=True,
    )
    indices = [idx for idx, _ in ranked[:top_n]]
    return movies_df["title"].iloc[indices].tolist()


def recommend_movies(title, movies_df, similarity_matrix, top_n=5):
    """Return top_n recommended movie titles excluding the queried movie."""
    matches = movies_df.index[movies_df["title"] == title]
    if len(matches) == 0:
        return []

    pos = movies_df.index.get_loc(matches[0])
    scores = [
        (i, score)
        for i, score in enumerate(similarity_matrix[pos])
        if i != pos
    ]
    scores.sort(key=lambda x: x[1], reverse=True)

    indices = [i for i, _ in scores[:top_n]]
    return movies_df["title"].iloc[indices].tolist()
