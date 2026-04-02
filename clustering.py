import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

def select_cluster_centers(points, top_k=50, cluster_k=10):
    """
    50点 → KMeans → 10簇中心
    """

    nbrs = NearestNeighbors(n_neighbors=6).fit(points)
    distances, _ = nbrs.kneighbors(points)

    score = np.sum(distances[:, 1:6], axis=1)

    top_idx = np.argsort(score)[:top_k]
    candidates = points[top_idx]

    kmeans = KMeans(n_clusters=cluster_k, random_state=0, n_init=10)
    labels = kmeans.fit_predict(candidates)

    centers = []

    for k in range(cluster_k):
        cluster_pts = candidates[labels == k]
        if len(cluster_pts) == 0:
            continue

        centroid = np.mean(cluster_pts, axis=0)
        dist = np.linalg.norm(cluster_pts - centroid, axis=1)
        centers.append(cluster_pts[np.argmin(dist)])

    return np.array(centers), top_idx