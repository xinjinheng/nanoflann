import numpy as np
import nanoflann_python as nanoflann

# 创建初始数据集
np.random.seed(42)
initial_points = np.random.rand(100, 3).astype(np.float32)

# 构建动态KD树
dynamic_kdtree = nanoflann.DynamicKDTreeL2Float(initial_points, leaf_max_size=10)

# 测试KNN搜索
query_point = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
indices, distances = dynamic_kdtree.knn_search(query_point, k=5)
print("初始KNN搜索结果：")
print("索引：", indices[0])
print("距离：", distances[0])

# 测试半径搜索
radius = 0.2
indices_list, distances_list = dynamic_kdtree.radius_search(query_point, radius)
print(f"\n初始半径搜索结果（半径={radius}）：")
print("索引：", indices_list[0])
print("距离：", distances_list[0])

# 添加新的点
new_points = np.random.rand(50, 3).astype(np.float32)
dynamic_kdtree.add_points(new_points)
print(f"\n添加了{new_points.shape[0]}个新点，现在总共有{100 + new_points.shape[0]}个点")

# 再次测试KNN搜索
indices, distances = dynamic_kdtree.knn_search(query_point, k=5)
print("\n添加新点后的KNN搜索结果：")
print("索引：", indices[0])
print("距离：", distances[0])

# 再次测试半径搜索
indices_list, distances_list = dynamic_kdtree.radius_search(query_point, radius)
print(f"\n添加新点后的半径搜索结果（半径={radius}）：")
print("索引：", indices_list[0])
print("距离：", distances_list[0])

# 删除一个点
remove_idx = 0
dynamic_kdtree.remove_point(remove_idx)
print(f"\n删除了索引为{remove_idx}的点")

# 再次测试KNN搜索
indices, distances = dynamic_kdtree.knn_search(query_point, k=5)
print("\n删除点后的KNN搜索结果：")
print("索引：", indices[0])
print("距离：", distances[0])

# 再次测试半径搜索
indices_list, distances_list = dynamic_kdtree.radius_search(query_point, radius)
print(f"\n删除点后的半径搜索结果（半径={radius}）：")
print("索引：", indices_list[0])
print("距离：", distances_list[0])

print("\n所有测试都已完成！")