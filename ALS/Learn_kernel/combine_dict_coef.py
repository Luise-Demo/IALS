import sympy as sp
# import numpy as np
# from system_settings.learing_settings import learning_settings

def combine_dict_coef(learning_setup, c=None):
    """
    结合字典基函数与系数，返回一个核函数（phi_kernel）。

    参数：
    learning_setup -- 学习设置，包含字典（dict）和真实系数（c_true）等信息。
    c -- 系数向量，如果没有提供，则使用 learning_setup.c_true 作为默认值。

    返回：
    phi_kernel -- 一个接受 x 并返回加权基函数和的函数。
    """
    if c is None:
        c = learning_setup['c_true']  # 如果未提供 c，则使用 c_true

    # 定义 phi_kernel 为一个返回零的函数
    x = sp.symbols('x')
    basis = learning_setup['dict']
    phi = 0 * x
    for i in range(len(basis)):
        phi += c[i] * basis[i]
    phi = sp.lambdify(x, phi, 'numpy')
    return phi



# 示例：测试函数的使用
# if __name__ == "__main__":
#     # 示例学习设置
#     learning_setup = learning_settings(1)
#     phi_kernel_func = combine_dict_coef(learning_setup,learning_setup['c'])
#
#     # 使用 phi_kernel 函数对输入 x 进行计算
#     result = phi_kernel_func(0.7)
#     print("phi_kernel 结果:", result)