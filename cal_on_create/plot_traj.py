import numpy as np
import matplotlib.pyplot as plt

# 1. 加载NPZ文件
data = np.load('data_0.npz')
trajectories = data['pathObj']  # 假设数据键为'path'

# 2. 选择一组轨迹（例如第0组）
group_index = 0
selected_group = trajectories[group_index]  # 形状变为 (10, 1, 50)

# 3. 重塑数据为 (10, 50)
reshaped_data = selected_group.squeeze()  # 去除单维度，得到形状 (10, 50)

# 4. 创建时间点数组
time_points = np.arange(50)

# 5. 绘制所有节点的折线图
plt.figure(figsize=(12, 6))

for node in range(10):
    plt.plot(time_points, reshaped_data[node], label=f'Node {node+1}')

# 6. 添加标签和图例
plt.xlabel('Time Step', fontsize=12)
plt.ylabel('Node Value', fontsize=12)
plt.title(f'Time Series of All Nodes (Group {group_index+1})', fontsize=14)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放在图外右侧
plt.grid(alpha=0.3)

# 7. 调整布局并显示
plt.tight_layout()
plt.show()