import os
import numpy as np
from openpyxl import Workbook, load_workbook
from scipy.spatial import cKDTree
# ======================
# 遍历txt文件
# ======================
def get_txt_files(input_path):
    files = []

    if os.path.isfile(input_path):
        if input_path.endswith(".txt") and "mcs" not in input_path.lower():
            files.append(input_path)
    else:
        for root, _, filenames in os.walk(input_path):
            for f in filenames:
                if f.endswith(".txt") and "mcs" not in f.lower():
                    files.append(os.path.join(root, f))

    return files


# ======================
# 写入Excel（追加）
# ======================
def write_to_excel(excel_path, file_name, front_pts, back_pts):
    """
    front_pts, back_pts: (5,3)
    """

    # 如果不存在就创建
    if not os.path.exists(excel_path):
        wb = Workbook()
        ws = wb.active
        ws.append(["文件名", "正反面", "X", "Y", "Z"])
    else:
        wb = load_workbook(excel_path)
        ws = wb.active

    # 排序（Z降序）
    front_pts = front_pts[np.argsort(-front_pts[:, 2])]
    back_pts = back_pts[np.argsort(-back_pts[:, 2])]

    # 写正面
    for p in front_pts:
        ws.append([file_name, "正面", p[0], p[1], p[2]])

    # 写反面
    for p in back_pts:
        ws.append([file_name, "反面", p[0], p[1], p[2]])

    wb.save(excel_path)





def append_nc_compare(excel_path, nc_data):
    wb = load_workbook(excel_path)
    ws = wb.active

    # ======================
    # 写表头（如果没有）
    # ======================
    if ws.cell(1, 6).value is None:
        ws.cell(1, 6, "NC_X")
        ws.cell(1, 7, "NC_Y")
        ws.cell(1, 8, "NC_Z")
        ws.cell(1, 9, "误差")

    # ======================
    # 预构建 KDTree（加速）
    # ======================
    tree_cache = {}

    for key in nc_data:
        tree_cache[key] = {}

        for side in ["front", "back"]:
            pts = nc_data[key][side]

            if pts is not None and len(pts) > 0:
                tree_cache[key][side] = cKDTree(pts)
            else:
                tree_cache[key][side] = None

    # ======================
    # 开始逐行匹配
    # ======================
    for row in ws.iter_rows(min_row=2):
        file_name = row[0].value
        side_cn = row[1].value  # 正面 / 反面

        if file_name not in nc_data:
            continue

        side = "front" if side_cn == "正面" else "back"

        tree = tree_cache[file_name][side]
        pts = nc_data[file_name][side]

        if tree is None:
            continue

        # ===== 当前算法点 =====
        try:
            x = float(row[2].value)
            y = float(row[3].value)
            z = float(row[4].value)
        except:
            continue

        query = np.array([x, y, z])

        # ===== 最近点匹配 =====
        dist, idx = tree.query(query)

        nearest = pts[idx]

        # ===== 写入 =====
        row[5].value = float(nearest[0])
        row[6].value = float(nearest[1])
        row[7].value = float(nearest[2])
        row[8].value = float(dist)   # ⭐误差

    wb.save(excel_path)