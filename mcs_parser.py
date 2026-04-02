import numpy as np
import re

def parse_mcs_file(path):
    """
    从UG输出txt中解析：
    origin, ex, ey, ez
    """

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    def extract_vector(keyword):
        pattern = rf"{keyword}.*?XC\s*=\s*([-\d\.]+).*?YC\s*=\s*([-\d\.]+).*?ZC\s*=\s*([-\d\.]+)"
        match = re.search(pattern, text, re.S)
        if not match:
            raise ValueError(f"无法解析 {keyword}")
        return np.array(list(map(float, match.groups())))

    def extract_origin():
        pattern = r"MCS 原点.*?XC\s*=\s*([-\d\.]+).*?YC\s*=\s*([-\d\.]+).*?ZC\s*=\s*([-\d\.]+)"
        match = re.search(pattern, text, re.S)
        if not match:
            raise ValueError("无法解析 MCS 原点")
        return np.array(list(map(float, match.groups())))

    origin = extract_origin()
    ex = extract_vector("X 轴矢量")
    ey = extract_vector("Y 轴矢量")
    ez = extract_vector("Z 轴矢量")

    return origin, ex, ey, ez