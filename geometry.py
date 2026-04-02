import numpy as np

def fit_plane_normal(pts):
    pts_centered = pts - np.mean(pts, axis=0)
    cov = np.cov(pts_centered.T)
    eigvals, eigvecs = np.linalg.eig(cov)
    normal = eigvecs[:, np.argmin(eigvals)]
    return normal / np.linalg.norm(normal)