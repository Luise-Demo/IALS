import numpy as np
import sympy as sp

def get_kernel_from_c_IALS(c, basis,local_basis):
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

    local=0*x
    n1=len(basis)
    for j in range(len(local_basis)):
        local+=c[n1+j]*local_basis[j]
    local_sympy=local
    local=sp.lambdify(x, local, 'numpy')

    return phi, phi_kernel_sympy,local,local_sympy



# if __name__ == '__main__':
#     learning_setup=learning_settings('typical_example_Lenard_Jones')
#     phi,phicheb=get_kernel_from_c(learning_setup['c'], learning_setup['dict'])
#     print(phi(2))
#     print(learning_setup['n'])


