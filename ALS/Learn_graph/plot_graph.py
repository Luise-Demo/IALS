import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def plot_graph(E):
    """绘制有向图及邻接矩阵可视化
    参数：
        E : numpy.ndarray - 邻接矩阵

    功能对应关系：
        MATLAB digraph -> networkx.DiGraph
        force布局 -> spring_layout
        spy图 -> plt.spy
        imagesc -> plt.imshow
    """

    # 创建画布和子图布局
    plt.figure(figsize=(10, 4.8))  # 换算MATLAB的500x240像素到英寸（假设dpi=80）
    plt.subplots_adjust(wspace=0.3)  # 设置子图间距

    # ===============================================
    # 左图：有向图可视化
    # ===============================================
    plt.subplot(1, 2, 1)

    # 创建有向图对象
    rows, cols = np.where(E != 0)  # 获取非零元素的行列索引
    edges = [(i, j, {'weight': E[i, j]}) for i, j in zip(rows, cols) if i != j]  # 过滤自环

    G = nx.DiGraph()
    G.add_edges_from(edges)

    # 绘制有向图
    pos = nx.kamada_kawai_layout(G)  # 类似MATLAB的force布局
    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}

    nx.draw_networkx(
        G, pos,
        edge_color='black',
        width=1,
        node_size=200,
        arrowsize=15,
        font_size=8
    )
    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=edge_labels,
        font_size=8,
        label_pos=0.5
    )

    plt.title("有向图")

    # ===============================================
    # 右图：邻接矩阵可视化
    # ===============================================
    plt.subplot(1, 2, 2)

    # 绘制稀疏矩阵结构
    plt.spy(E, markersize=5, color='black')

    # 添加伪彩色图
    plt.imshow(E.T, cmap='gray_r', origin='lower')  # 转置矩阵并翻转颜色映射
    plt.colorbar(shrink=0.8)

    plt.title("邻接矩阵")

    # 调整布局
    plt.tight_layout()
    plt.show()



