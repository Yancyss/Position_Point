#这里配置文件路径

#要读的数据
INPUT_PATH = "./data"   # 可以是文件 or 文件夹
OUTPUT_EXCEL = "./result.xlsx"

#正反面的坐标系
FRONT_MCS_PATH = "./data/mcs_front.txt"
BACK_MCS_PATH = "./data/mcs_back.txt"

#簇数
CLUSTER_NUM = 10

POINT_IN_ONE_CLUSTER = 5
#簇数*标记点数
TOP_K_CANDIDATES = CLUSTER_NUM*POINT_IN_ONE_CLUSTER

