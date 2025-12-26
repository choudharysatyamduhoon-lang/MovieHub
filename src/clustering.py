import pickle
from sklearn.cluster import KMeans

def cluster_movies(tfidf_matrix, model_path):
    n_samples = tfidf_matrix.shape[0]
    n_clusters = min(5, n_samples)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(tfidf_matrix)

    with open(model_path, "wb") as f:
        pickle.dump(kmeans, f)

    return clusters
