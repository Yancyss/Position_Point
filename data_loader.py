import numpy as np

import numpy as np

def load_points(path):
    points = []

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")

            # 只保留3列的数值行
            if len(parts) != 3:
                continue

            try:
                xyz = list(map(float, parts))
                points.append(xyz)
            except:
                continue

    return np.array(points)