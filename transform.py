import numpy as np

def transform(points, origin, ex, ey, ez):
    R = np.vstack([ex, ey, ez]).T
    return (points - origin) @ R