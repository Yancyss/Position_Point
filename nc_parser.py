import os
import re
import numpy as np


# ======================
# 解析单个 .001 文件
# ======================
def parse_nc_file(file_path):
    """
    提取所有 G00/G01 的 XYZ
    """
    points = []

    pattern = re.compile(r"X([-+]?\d+\.?\d*)Y([-+]?\d+\.?\d*)Z([-+]?\d+\.?\d*)")

    with open(file_path, "r", errors="ignore") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                x, y, z = map(float, match.groups())
                points.append([x, y, z])

    return np.array(points)


# ======================
# 遍历所有 .001 文件
# ======================
def load_all_nc_files(folder):
    """
    返回：
    {
        "G26705111-1": {
            "front": np.array,
            "back": np.array
        }
    }
    """

    data = {}

    for root, _, files in os.walk(folder):
        for f in files:
            if not f.endswith(".001"):
                continue

            full_path = os.path.join(root, f)

            # 拆文件名
            name = os.path.splitext(f)[0]  # G26705111-1_BM
            base, side = name.rsplit("_", 1)

            side = side.upper()

            pts = parse_nc_file(full_path)

            if base not in data:
                data[base] = {"front": None, "back": None}

            if side == "ZM":
                data[base]["front"] = pts
            elif side == "BM":
                data[base]["back"] = pts

    return data