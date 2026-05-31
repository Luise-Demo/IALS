#这个脚本用于生成供数值积分的基函数，按节点和基给出返回值
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline

#这里稍微有一点疑惑，边界值为0的函数节点是怎么设计的
def spline_basis_python(lb, rb, knot_num, deg, free_bdry):
    """
    使用 Python 生成 B 样条基函数
    输入参数:
        lb: 样条函数定义域的左边界
        rb: 样条函数定义域的右边界
        knot_num: 节点的数量
        deg: 多项式的阶数 (deg+1 为实际多项式阶数)
        free_bdry: 如果为 True，边界值是自由的；否则边界值为 0

    输出:
        basis: 一个包含所有基函数的列表，每个基函数是一个函数句柄
        knots: 生成的节点位置
    """
    # 根据边界条件生成节点
    if free_bdry:
        knots = np.concatenate(([lb] * (deg - 1), np.linspace(lb, rb, knot_num + 1), [rb] * (deg - 1)))
        N = knot_num + deg - 1
    else:
        knots = np.linspace(lb, rb, knot_num + 1)
        N = knot_num - deg + 1

    basis = []
    for i in range(N):
        coef = np.zeros(N)
        coef[i] = 1
        # 生成 B 样条并创建基函数
        sp = BSpline(knots, coef, deg)
        basis.append(lambda x, sp=sp: sp(x))  # 使用闭包保存 sp

    return basis, knots


# 调试：定义样条的边界，节点数量和阶数
# lb = -4
# rb = 2
# knot_num = 10
# deg = 4
# free_bdry = True
#
# # 调用函数生成基函数和节点
# basis, knots = spline_basis_python(lb, rb, knot_num, deg, free_bdry)
#
# # 测试绘制部分
# x = np.linspace(lb, rb, 400)
# for func in basis:
#     plt.plot(x, func(x))
# plt.title(f"B-Splines with {knot_num} knots and degree {deg}")
# plt.show()