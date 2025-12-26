import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def compute_similarity(tfidf_matrix, output_path):
    similarity_matrix = cosine_similarity(tfidf_matrix)
    np.save(output_path, similarity_matrix)
    return similarity_matrix
