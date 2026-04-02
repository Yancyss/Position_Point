import numpy as np
from openpyxl import load_workbook
from scipy.spatial import cKDTree
from nc_parser import load_all_nc_files

EXCEL_PATH = "./result.xlsx"
NC_FOLDER = "./data/N1"


def debug_compare():
    print("🚀 开始NC对比调试")

    # ======================
    # 读取NC数据
    # ======================
    nc_data = load_all_nc_files(NC_FOLDER)

    print("\n📦 NC数据内容：")
    for k, v in nc_data.items():
        print(f"{k} | front: {None if v['front'] is None else len(v['front'])} | back: {None if v['back'] is None else len(v['back'])}")

    # ======================
    # 读取Excel
    # ======================
    wb = load_workbook(EXCEL_PATH)
    ws = wb.active

    # ======================
    # 表头检查
    # ======================
    if ws.cell(1, 6).value is None:
        ws.cell(1, 6, "NC_X")
        ws.cell(1, 7, "NC_Y")
        ws.cell(1, 8, "NC_Z")
        ws.cell(1, 9, "误差")

    # ======================
    # 预构建KDTree（优化）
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

    print("\n📊 开始逐行匹配：")

    # ======================
    # 逐行处理
    # ======================
    for row in ws.iter_rows(min_row=2):
        r = row[0].row  # ⭐ 当前行号（关键）

        file_name = str(row[0].value).strip()
        side_cn = str(row[1].value).strip()

        print(f"\n➡ 当前行: {file_name} | {side_cn}")

        if file_name not in nc_data:
            print("❌ 找不到对应NC文件")
            continue

        side = "front" if side_cn == "正面" else "back"

        pts = nc_data[file_name][side]
        tree = tree_cache[file_name][side]

        if pts is None or tree is None:
            print("❌ 该面没有NC数据")
            continue

        print(f"✅ NC点数量: {len(pts)}")

        # ======================
        # 当前点
        # ======================
        try:
            x = float(row[2].value)
            y = float(row[3].value)
            z = float(row[4].value)
        except:
            print("❌ 点数据异常")
            continue

        query = np.array([x, y, z])

        # ======================
        # 最近点匹配
        # ======================
        dist, idx = tree.query(query)
        nearest = pts[idx]

        print(f"🎯 最近点: {nearest} | 误差: {dist:.6f}")

        # ======================
        # 写入（⭐修复点）
        # ======================
        ws.cell(row=r, column=6, value=float(nearest[0]))
        ws.cell(row=r, column=7, value=float(nearest[1]))
        ws.cell(row=r, column=8, value=float(nearest[2]))
        ws.cell(row=r, column=9, value=float(dist))

    # ======================
    # 保存
    # ======================
    wb.save(EXCEL_PATH)

    print("\n🎉 调试完成，已写入Excel")


# ======================
# 入口
# ======================
if __name__ == "__main__":
    debug_compare()