import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

def extract_features(df, model_path):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["genres"])

    with open(model_path, "wb") as f:
        pickle.dump(tfidf, f)

    return tfidf_matrix
