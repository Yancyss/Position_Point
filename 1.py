import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

# ======================
# Step1：读取数据
# ======================
points = np.loadtxt("./data/N1/0331/G26705139-1.txt", delimiter=",")

# ======================
# Step2：改进版 —— 10个“簇中心点”选择
# ======================
# -------- Step2.1：计算局部密度（KNN）
nbrs = NearestNeighbors(n_neighbors=6).fit(points)
distances, indices = nbrs.kneighbors(points)

# 用前5个邻居距离和作为“密度指标”
dist_sum = np.sum(distances[:, 1:6], axis=1)

# -------- Step2.2：先选 top50 个“高密度候选点”
top50_idx = np.argsort(dist_sum)[:50]
candidate_points = points[top50_idx]

# -------- Step2.3：对 top50 做 KMeans 聚类 → 10簇
kmeans = KMeans(n_clusters=10, random_state=0, n_init=10)
labels = kmeans.fit_predict(candidate_points)

centers = []

# -------- Step2.4：每一簇取“真实中心点（均值最近点）”
for k in range(10):
    cluster_pts = candidate_points[labels == k]

    if len(cluster_pts) == 0:
        continue

    centroid = np.mean(cluster_pts, axis=0)

    # 找最近真实点（避免中心落在空域）
    d = np.linalg.norm(cluster_pts - centroid, axis=1)
    best_pt = cluster_pts[np.argmin(d)]

    centers.append(best_pt)

centers = np.array(centers)

print("最终簇中心点数量:", len(centers))


# ======================
# Step3：两两配对
# ======================
def pair_points(points):
    dist_matrix = cdist(points, points)
    np.fill_diagonal(dist_matrix, np.inf)

    pairs = []
    used = set()

    while len(used) < len(points):
        i, j = np.unravel_index(np.argmin(dist_matrix), dist_matrix.shape)

        if i in used or j in used:
            dist_matrix[i, j] = np.inf
            continue

        pairs.append((points[i], points[j]))
        used.add(i)
        used.add(j)

        dist_matrix[i, :] = np.inf
        dist_matrix[:, i] = np.inf
        dist_matrix[j, :] = np.inf
        dist_matrix[:, j] = np.inf

    return pairs

pairs = pair_points(centers)

# ======================
# Step4：局部平面法向
# ======================
def fit_plane_normal(pts):
    pts_centered = pts - np.mean(pts, axis=0)
    cov = np.cov(pts_centered.T)
    eigvals, eigvecs = np.linalg.eig(cov)
    normal = eigvecs[:, np.argmin(eigvals)]
    return normal / np.linalg.norm(normal)

cluster_indices = indices[top50_idx]

normals = []
for idx in cluster_indices:
    normals.append(fit_plane_normal(points[idx]))

normals = np.array(normals)

# ======================
# Step5：全局法向
# ======================
ref = normals[0]
aligned = []

for n in normals:
    if np.dot(n, ref) < 0:
        n = -n
    aligned.append(n)

aligned = np.array(aligned)

global_normal = np.mean(aligned, axis=0)
global_normal /= np.linalg.norm(global_normal)

# ======================
# Step6：分两组
# ======================
groupA = []
groupB = []
pair_order = []

for p1, p2 in pairs:
    if np.dot(p2 - p1, global_normal) > 0:
        groupA.append(p2)
        groupB.append(p1)
        pair_order.append((p1, p2))
    else:
        groupA.append(p1)
        groupB.append(p2)
        pair_order.append((p1, p2))

groupA = np.array(groupA)
groupB = np.array(groupB)

# ======================
# Step7：坐标系
# ======================
origin_front = np.array([-2775.462170452, 3602.092011182, -2835.055681097])
ex_front = np.array([0.124765064, -0.905122519, -0.406431919])
ey_front = np.array([0.570767802, -0.269592018, 0.775592844])
ez_front = np.array([-0.811577350, -0.328745144, 0.482979125])

origin_back = np.array([-4155.143665134, 3043.225265985, -2013.991168196])
ex_back = np.array([-0.124765064, 0.905122519, 0.406431919])
ey_back = np.array([0.570767802, -0.269592018, 0.775592844])
ez_back = np.array([0.811577350, 0.328745144, -0.482979125])

def transform(points, origin, ex, ey, ez):
    R = np.vstack([ex, ey, ez]).T
    return (points - origin) @ R

# ======================
# Step8：判断正反面
# ======================
A_front = transform(groupA, origin_front, ex_front, ey_front, ez_front)
B_front = transform(groupB, origin_front, ex_front, ey_front, ez_front)

if np.mean(A_front[:, 2]) > np.mean(B_front[:, 2]):
    front_group = groupA
    back_group = groupB
else:
    front_group = groupB
    back_group = groupA

# ======================
# Step9：映射
# ======================
front_mapped = transform(front_group, origin_front, ex_front, ey_front, ez_front)
back_mapped = transform(back_group, origin_back, ex_back, ey_back, ez_back)

# ======================
# Step10：输出
# ======================
print("\n===== 正面点（原始）=====")
for p in front_group:
    print(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}")

print("\n===== 反面点（原始）=====")
for p in back_group:
    print(f"{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}")

print("\n===== 正面点（映射后）=====")
for p in front_mapped:
    print(f"{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}")

print("\n===== 反面点（映射后）=====")
for p in back_mapped:
    print(f"{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}")