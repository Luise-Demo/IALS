"""
这里还未完成切比雪夫近似
"""
import warnings
import numpy as np
import sympy as sp
# from learing_settings import  learning_settings

def get_kernel_from_c(c, basis, support=None):
    """
    根据系数和基函数生成核函数

    参数:
        c (np.ndarray): 系数向量
        basis (list): 基函数列表
        support (tuple): 函数定义域(默认[0,10])

    返回:
        tuple: (phi函数, phi_cheb近似函数)
    """

    # 生成原始核函数
    x=sp.symbols('x')
    phi=0*x
    for i in range(len(basis)):
        phi+=c[i]*basis[i]
    phi_kernel_sympy=phi
    phi=sp.lambdify(x, phi, 'numpy')
    # Chebfun近似处理
    phi_cheb = phi  # 默认返回相同函数
    return phi, phi_cheb, phi_kernel_sympy



# if __name__ == '__main__':
#     learning_setup=learning_settings('typical_example_Lenard_Jones')
#     phi,phicheb=get_kernel_from_c(learning_setup['c'], learning_setup['dict'])
#     print(phi(2))
#     print(learning_setup['n'])


