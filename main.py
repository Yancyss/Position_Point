import os
import numpy as np

from config import *
from data_loader import load_points
from mcs_parser import parse_mcs_file
from clustering import select_cluster_centers
from geometry import fit_plane_normal
from transform import transform
from io_utils import get_txt_files, write_to_excel

from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from nc_parser import load_all_nc_files
from io_utils import append_nc_compare

# ======================
# 工具：配对
# ======================
def pair_points(points):
    dist = cdist(points, points)
    np.fill_diagonal(dist, np.inf)

    pairs = []
    used = set()

    while len(used) < len(points):
        i, j = np.unravel_index(np.argmin(dist), dist.shape)

        if i in used or j in used:
            dist[i, j] = np.inf
            continue

        pairs.append((points[i], points[j]))
        used.add(i)
        used.add(j)

        dist[i, :] = np.inf
        dist[:, i] = np.inf
        dist[j, :] = np.inf
        dist[:, j] = np.inf

    return pairs


# ======================
# 核心：处理单个文件
# ======================
def process_one_file(file_path, front_mcs, back_mcs):
    # ===== 读取点云 =====
    points = load_points(file_path)

    # ===== 聚类选点 =====
    centers, top_idx = select_cluster_centers(points)

    # ===== 法向 =====
    nbrs = NearestNeighbors(n_neighbors=6).fit(points)
    _, indices = nbrs.kneighbors(points)

    cluster_indices = indices[top_idx]

    normals = []
    for idx in cluster_indices:
        normals.append(fit_plane_normal(points[idx]))

    normals = np.array(normals)

    ref = normals[0]
    aligned = []

    for n in normals:
        if np.dot(n, ref) < 0:
            n = -n
        aligned.append(n)

    global_normal = np.mean(aligned, axis=0)
    global_normal /= np.linalg.norm(global_normal)

    # ===== 配对 =====
    pairs = pair_points(centers)

    groupA = []
    groupB = []

    for p1, p2 in pairs:
        if np.dot(p2 - p1, global_normal) > 0:
            groupA.append(p2)
            groupB.append(p1)
        else:
            groupA.append(p1)
            groupB.append(p2)

    groupA = np.array(groupA)
    groupB = np.array(groupB)

    # ===== 坐标系 =====
    origin_f, ex_f, ey_f, ez_f = front_mcs
    origin_b, ex_b, ey_b, ez_b = back_mcs

    # ===== 判断正反面 =====
    A_f = transform(groupA, origin_f, ex_f, ey_f, ez_f)
    B_f = transform(groupB, origin_f, ex_f, ey_f, ez_f)

    if np.mean(A_f[:, 2]) > np.mean(B_f[:, 2]):
        front, back = groupA, groupB
    else:
        front, back = groupB, groupA

    # ===== 映射 =====
    front_mapped = transform(front, origin_f, ex_f, ey_f, ez_f)
    back_mapped = transform(back, origin_b, ex_b, ey_b, ez_b)

    return front_mapped, back_mapped


# ======================
# 主程序
# ======================
def main():
    print("🚀 开始处理...")

    # ===== 读取MCS =====
    front_mcs = parse_mcs_file(FRONT_MCS_PATH)
    back_mcs = parse_mcs_file(BACK_MCS_PATH)

    print("✅ 已加载MCS坐标系")

    # ===== 获取所有txt =====
    files = get_txt_files(INPUT_PATH)

    print(f"📂 共发现 {len(files)} 个文件")

    if len(files) == 0:
        print("⚠️ 未找到txt文件")
        return

    # ===== 批处理 =====
    for i, file_path in enumerate(files):
        try:
            print(f"\n🔄 处理 ({i+1}/{len(files)}): {file_path}")

            front_pts, back_pts = process_one_file(file_path, front_mcs, back_mcs)

            # 文件名（不含路径和后缀）
            name = os.path.splitext(os.path.basename(file_path))[0]

            # 写入Excel
            write_to_excel(OUTPUT_EXCEL, name, front_pts, back_pts)

            print(f"✔ 完成: {name}")

        except Exception as e:
            print(f"❌ 失败: {file_path}")
            print("原因:", e)

    print("\n🎉 全部处理完成！")



# ======================
# 入口
# ======================
if __name__ == "__main__":
    main()