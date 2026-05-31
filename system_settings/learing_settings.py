#返回learning_setup(字典型)，键为dict（基函数），c（系数），kernel_support(支持的核函数范围)，n(基函数维度)
#这里大部分基函数还没有列入（kuramoto、multiple），仅使用了较为简单的几个版本
import sympy as sp
import numpy as np
from scipy.interpolate import BSpline

from system_settings.get_kernel_from_c import get_kernel_from_c
def sigmoid(z):
    """sympy 版 sigmoid：σ(z)=1/(1+e^{-z})"""
    return 1 / (1 + sp.exp(-z))

def learning_settings(basisType, dyn_sys=None, df=None,opts=None):
    """
    设置用于学习交互核的参数和基础函数。

    :param basisType: 基础函数类型，可以是数字或字符串，表示不同的核类型。
    :param dyn_sys: 动力系统对象 (可选)。
    :param opts: 额外的选项字典 (可选)。
    :return: learning_setup，包含核的设置和基础函数信息。
    """
    learning_setup = {}
    x=sp.Symbol('x')
    # if isinstance(basisType, (int, float)):
    #     print(f"Parametric inference: kernel-type = {basisType}")
    # else:
    #     print(f"Nonparametric inference: kernel-type = {basisType}")

    # 根据 basisType 设置基础函数和参数
    if basisType == 1:  # 字典 1
        p, q, cut = 8, 2, 0.5
        learning_setup['dict'] = [
            # 当 |x| > cut 时返回 x^(-p-1)，否则为0
            sp.Piecewise((x ** (-p - 1), sp.Abs(x) > cut), (0, True)),
            # 当 |x| > cut 时返回 x^(-q-1)，否则为0
            sp.Piecewise((x ** (-q - 1), sp.Abs(x) > cut), (0, True)),
            # 当 |x| <= cut 时返回1，否则为0
            sp.Piecewise((1, sp.Abs(x) <= cut), (0, True)),
            # 常数项1
            1,
            # x的平方项
            x ** 2
        ]
        learning_setup['c'] = np.array([-0.3333, 1.3333, -160, 3, -2])

    elif basisType == 2:  # 字典 2
        learning_setup['dict'] = [
            lambda x: x ** 2,
            lambda x: np.abs(x),
            lambda x: np.cos(x)
        ]
        learning_setup['c'] = np.array([0.1, 0.1, 3]).reshape(-1, 1)

    elif basisType == 3:  # 字典 3
        n = 10
        learning_setup['dict'] = [lambda x, i=i: np.sin(x * i + i) * 2 ** (i - 2) for i in range(1, n + 1)]
        learning_setup['c'] = np.ones(n)

    elif basisType == 4:  # 字典 1 (另一种定义)
        p, q, cut = 2, 0.2, 0.5
        dict1 = lambda x: x ** (-p - 1) * (np.abs(x) >= cut)
        dict2 = lambda x: -x ** (-q - 1) * (np.abs(x) >= cut)
        dict3 = lambda x: -1 * (np.abs(x) <= cut)
        c1, c2 = -1, 1
        c3 = (c1 * dict1(cut) + c2 * dict2(cut)) / dict3(cut)
        learning_setup['dict'] = [dict1, dict2, dict3]
        learning_setup['c'] = np.array([c1, c2, c3])

    elif basisType == 5:  # 核函数设置 5
        learning_setup['dict'] = [
            lambda x: x ** 2,
            lambda x: x ** 4,
            lambda x: np.zeros_like(x) + 1
        ]
        learning_setup['c'] = np.array([-10, -10, -0.1])

    elif basisType == 6:  # Lennard-Jones 模型
        p, q, cut = 8, 2, 0.5
        learning_setup['dict'] = [
            x ** (-p - 1) * sp.Piecewise((1,np.abs(x) > cut),(0,True)),
            x ** (-q - 1) * sp.Piecewise((1,np.abs(x) > cut),(0,True)),
            sp.Piecewise((1,np.abs(x) <= cut),(0,True)),
        ]
        learning_setup['c'] = np.array([-0.3333, 1.3333, -160])

    elif basisType=='Polynomial':
        learning_setup['dict'] = [
            1,
            x,
            x*x,
            x**3,
            x**4,
            x**5,
                    ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1, 1, 1, 1,1])

    elif basisType == 'p':
        # x 在这里默认就是 z-score 之后的变量
        thetas = [-2, -1, 0, 1, 2]  # 5个阈值（z-score）
        sms = [0.5, 1.0]  # 2种尺度 s_m

        learning_setup['dict'] = [x]
        # 10个基函数：tanh((x-theta)/s)
        for s in sms:
            for th in thetas:
                learning_setup['dict'].append(sp.tanh((x - th) / s))

        # 转 numpy 函数
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        # 系数初始化（10个）
        learning_setup['c'] = np.ones(len(learning_setup['dict']))

    #这里值得注意的是负值的溢出非常容易发生
    elif basisType=='ictal':
        learning_setup['dict']=[
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            x,
            sp.tanh(x),
            sp.tanh(2*x),
            sp.exp(-sp.Abs(x))*sp.sign(x),
            sp.exp(-2*sp.Abs(x))*sp.sign(x),
            -x*sp.exp(-x**2)
        ]
        learning_setup['dict_sympy'] = []
        for i in range(7):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1,1,1])

    elif basisType=='ictal_no_const':
        learning_setup['dict'] = [
            x,
            sp.tanh(x),
            sp.tanh(2 * x),
            sp.exp(-sp.Abs(x)) * sp.sign(x),
            sp.exp(-2 * sp.Abs(x)) * sp.sign(x),
            -x * sp.exp(-x ** 2)
        ]
        learning_setup['dict_sympy'] = []
        for i in range(6):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1, 1, 1, 1, 1])

    elif basisType=='Polynomial+activation function':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            x,
            x**3,
            sp.exp(-x*x),
            sp.tanh(x),

        ]
        learning_setup['dict_sympy'] = []
        for i in range(5):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1])

    elif basisType=='3-Polynomial':
        learning_setup['dict'] = [
            x,
            x**2,
            x**3,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1,1])

    elif basisType=='5-Polynomial':
        learning_setup['dict'] = [
            x,
            x ** 2,
            x ** 3,
            x**4,
            x**5,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1, 1,1,1])

    elif basisType=='1235-polynomial':
        learning_setup['dict'] = [
            x,
            x ** 2,
            x ** 3,
            x ** 5
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1, 1, 1])

    elif basisType=='after_checking':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            1 / (1 + sp.exp(-2 * (x - 2)))
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1])

    elif basisType=='Local':
        learning_setup['dict'] = [
            1,
            x,
            sp.tanh(x),
            sp.tanh(2 * x),
            sp.exp(-x) * sp.sign(x),
            sp.exp(-2 * x) * sp.sign(x),
            -x * sp.exp(-x ** 2),
            0,
            0,
            0,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([100, 100, 100, 100, 100, 100, 100, 100,100,100])

    elif basisType=='HHmodel':
        learning_setup['dict']=[1/(1+sp.exp(-x)),0,0]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy=sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([100,100,100])

    elif basisType=='Test':
        learning_setup['dict'] = [
            1,
            x,
            sp.tanh(x),
            sp.tanh(2 * x),
            sp.exp(-x) * sp.sign(x),
            sp.exp(-2 * x) * sp.sign(x),
            -x * sp.exp(-x ** 2),
            0,
            0,
            0,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([100, 100, 100, 100, 100, 100, 100, 200, 200,200])

    elif basisType=='huifuqi':
        learning_setup['dict'] = [
            sp.Piecewise((1/(1+sp.exp(-x+10)),x<0),(0,True)),
            sp.sign(x)/(1+sp.Abs(x)),
            sp.exp(-x)/sp.sin(500*x),
            1,
            x,
            sp.exp(-x),
            0,
            0
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1, 1, 1, 1, 1,1,1])

    elif basisType=='typical_example_Lenard_Jones':
        learning_setup['dict'] = []
        learning_setup['dict_sympy']=[]
        for k in range(3):
            # 闭包处理：固定k值（避免lambda捕获变量问题）
            learning_setup['dict'].append(
                (x ** (-9)) * (sp.Piecewise((1, sp.Abs(x) > 0.5+0.25*k), (0, True)))
            )

        # 类型2: x^(-3) 型基函数（索引3-5，对应MATLAB的4-6）
        for k in range(3,6):
            learning_setup['dict'].append(
                (x ** (-3)) * (sp.Piecewise((1, sp.Abs(x) > 0.5+0.25*(k-3)), (0, True)))
            )

        # 类型3: 指示函数（索引6-9，对应MATLAB的7-10）
        for k in range(6,10):
            learning_setup['dict'].append(
                sp.Piecewise((1.0, sp.Abs(x) <= (0.5+0.25*(k-6))), (0, True))
            )
        for i in range(10):
            dict_sympy=sp.lambdify(x,learning_setup['dict'][i],modules='numpy' )
            learning_setup['dict_sympy'].append(dict_sympy)
        # ============== 基函数系数设置 ==============
        # 注意Python使用0-based索引（对应MATLAB的1-based）
        learning_setup['c']=np.zeros(10)
        learning_setup['c'][0] = -1 / 3  # MATLAB索引1 → Python索引0
        learning_setup['c'][3] = 4 / 3  # MATLAB索引4 → Python索引3
        learning_setup['c'][6] = -160  # MATLAB索引7 → Python索引6

        #保存基函数使用的类型
        learning_setup['basis_case'] = 'typical_example_Lenard_Jones'

    elif basisType=='build data':
        learning_setup['dict'] = [
            sp.sin(x),
            0
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([100,200])

    elif basisType=='learn from data':
        learning_setup['dict'] = [
            sp.cos(x),
            sp.sin(2*x),
            0*x,
            0*x,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([100,100,100, 100])

    elif basisType=='fourier':
        learning_setup['dict'] = [
            sp.sin(x),
            sp.cos(x),
            sp.cos(2*x),
            sp.sin(2*x),
            sp.sin(3*x),
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1])


    elif basisType=='5-fourier':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            sp.sin(x),
            sp.cos(x),
            sp.cos(2*x),
            sp.sin(2*x),
            sp.sin(3*x),
            sp.cos(3*x),
            sp.sin(4*x),
            sp.sin(5*x),
            sp.cos(4*x),
            sp.cos(5*x),
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1,1,1,1,1,1,1])

    elif basisType=='7-fourier':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            sp.sin(x),
            sp.cos(x),
            sp.cos(2*x),
            sp.sin(2*x),
            sp.sin(3*x),
            sp.cos(3*x),
            sp.sin(4*x),
            sp.sin(5*x),
            sp.cos(4*x),
            sp.cos(5*x),
            sp.sin(6*x),
            sp.cos(6*x),
            sp.sin(7*x),
            sp.cos(7*x),
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1,1,1,1,1,1,1,1,1,1,1])

    elif basisType == 'Designed-LJ_piecewise':
        learning_setup['dict'] = []

        # 便捷函数：1_{x >= a} 和 1_{0 <= x <= b}
        def ind_ge(a):
            # 1_{[a, +∞)}(x)
            return sp.Piecewise((0, x < a), (1, True))

        def ind_0_le(b):
            # 1_{[0, b]}(x) ；如果你担心 x<0，可加条件 (x >= 0) & (x <= b)
            return sp.Piecewise((1, x < b), (0, True))

        # --- 第一组: psi_{1+k} = x^{-9} * 1_{[0.25k+0.5, +∞)}, k = 0,1,2 ---
        for k in range(3):
            a_k = 0.25 * k + 0.5
            learning_setup['dict'].append(x ** (-9) * ind_ge(a_k))

        # --- 第二组: psi_{4+k} = x^{-3} * 1_{[0.25k+0.5, +∞)}, k = 0,1,2 ---
        for k in range(3):
            a_k = 0.25 * k + 0.5
            learning_setup['dict'].append(x ** (-3) * ind_ge(a_k))

        # --- 第三组: psi_{7+k} = 1_{[0, 0.25k+0.5]}, k = 0,1,2,3 ---
        for k in range(4):
            b_k = 0.25 * k + 0.5
            learning_setup['dict'].append(ind_0_le(b_k))

        # lambdify 成 numpy 版本
        learning_setup['dict_sympy'] = []
        for expr in learning_setup['dict']:
            dict_sympy = sp.lambdify(x, expr, modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        # 初始系数，可以先全设为 1 或小随机数，实际会在 ALS 里学出来
        learning_setup['c'] = np.ones(len(learning_setup['dict']), dtype=float)

    elif basisType == 'Known-LJ_piecewise':
        learning_setup['dict'] = []

        # 便捷函数：1_{x >= a} 和 1_{0 <= x <= b}
        def ind_ge(a):
            # 1_{[a, +∞)}(x)
            return sp.Piecewise((0, x < a), (1, True))

        def ind_0_le(b):
            # 1_{[0, b]}(x) ；如果你担心 x<0，可加条件 (x >= 0) & (x <= b)
            return sp.Piecewise((1, x < b), (0, True))

        # --- 第一组: psi_{1+k} = x^{-9} * 1_{[0.25k+0.5, +∞)}, k = 0,1,2 ---

        a_k =0.5
        learning_setup['dict'].append(x ** (-9) * ind_ge(a_k))
        # --- 第二组: psi_{4+k} = x^{-3} * 1_{[0.25k+0.5, +∞)}, k = 0,1,2 ---
        learning_setup['dict'].append(x ** (-3) * ind_ge(a_k))
        # --- 第三组: psi_{7+k} = 1_{[0, 0.25k+0.5]}, k = 0,1,2,3 ---
        b_k =0.5
        learning_setup['dict'].append(ind_0_le(b_k))

        # lambdify 成 numpy 版本
        learning_setup['dict_sympy'] = []
        for expr in learning_setup['dict']:
            dict_sympy = sp.lambdify(x, expr, modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        # 初始系数，可以先全设为 1 或小随机数，实际会在 ALS 里学出来
        learning_setup['c'] = np.ones(len(learning_setup['dict']), dtype=float)

    elif basisType=='Known_Local':
        learning_setup['dict'] = [
            x,
            -x ** 3,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1, 1])

    elif basisType=='L':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            x,
            x**3,
            x**5,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1])

    elif basisType=='S':
        thetas = [-2, -1, -0.2, 0.2, 1, 2]
        betas = [1, 1, 2, 2, 1, 1]
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            1/(1+sp.exp(-(betas[0] * (x - thetas[0])))),
            1/(1+sp.exp(-(betas[1] * (x - thetas[1])))),
            1/(1+sp.exp(-(betas[2] * (x - thetas[2])))),
            1/(1+sp.exp(-(betas[3] * (x - thetas[3])))),
            1/(1+sp.exp(-(betas[4] * (x - thetas[4])))),
            1/(1+sp.exp(-(betas[5] * (x - thetas[5])))),
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1,1,1,1,1,1])

    elif basisType == 'LocalSmallStrong':
        beta_tanh = 1.0
        beta_sig = 1.0
        theta = 0.0

        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),  # “常数1”且保持表达式结构
            x,
            x ** 3,
            sp.tanh(beta_tanh * x),
            sigmoid(beta_sig * (x - theta)),
        ]

        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        learning_setup['c'] = np.ones(len(learning_setup['dict']))  # 或 np.full(..., 100)


    # =========================
    # elif 分支 2：交互项 Phi(x) 的生理常用库
    # {x, tanh(beta*x), sigmoid(beta*(x-theta)) - 0.5}
    # =========================
    elif basisType == 'PhiPhysio':
        beta_tanh = 1.0
        beta_sig = 1.0
        theta = 0.0

        learning_setup['dict'] = [
            x,
            sp.tanh(beta_tanh * x),
            sigmoid(beta_sig * (x - theta)) - sp.Rational(1, 2),  # 居中：Phi(0)≈0
        ]

        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        learning_setup['c'] = np.ones(len(learning_setup['dict']))  # 或 np.full(..., 100)

    elif basisType == 'LocalSmallStrong+fourier5':
        beta_tanh = 1.0
        beta_sig = 1.0
        theta = 0.0

        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),  # “常数1”且保持表达式结构
            x,
            x ** 3,
            sp.tanh(beta_tanh * x),
            sigmoid(beta_sig * (x - theta)),
            sp.sin(x),
            sp.cos(x),
            sp.sin(2*x),
            sp.cos(2*x),
            sp.sin(3*x),
            sp.cos(3*x),
            sp.sin(4*x),
            sp.cos(4*x),
            sp.sin(5*x),
            sp.cos(5*x),
        ]

        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        learning_setup['c'] = np.ones(len(learning_setup['dict']))  # 或 np.full(..., 100)

    elif basisType == 'PhiPhysio+fourier5':
        beta_tanh = 1.0
        beta_sig = 1.0
        theta = 0.0

        learning_setup['dict'] = [
            x,
            sp.tanh(beta_tanh * x),
            sigmoid(beta_sig * (x - theta)) - sp.Rational(1, 2),  # 居中：Phi(0)≈0
            sp.sin(x),
            sp.cos(x),
            sp.sin(2 * x),
            sp.cos(2 * x),
            sp.sin(3 * x),
            sp.cos(3 * x),
            sp.sin(4 * x),
            sp.cos(4 * x),
            sp.sin(5 * x),
            sp.cos(5 * x),
        ]

        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        learning_setup['c'] = np.ones(len(learning_setup['dict']))  # 或 np.full(..., 100)

    # elif isinstance(basisType, str) and basisType.startswith('LocalSmallStrong'):
    #     idx = 0
    #     if '_' in basisType:
    #         try:
    #             idx = int(basisType.rsplit('_', 1)[1])
    #         except Exception:
    #             idx = 0
    #
    #     # 11 组：覆盖 温和/中等/强饱和 + sigmoid/tanh 谁更强 + 阈值左右平移
    #     # (beta_tanh, beta_sig, theta)
    #     PARAMS = [
    #         (0.5, 0.5, 0.0),  # 很温和：两种非线性都弱
    #         (1.0, 1.0, 0.0),  # 经典基线
    #         (2.0, 2.0, 0.0),  # 强非线性
    #         (4.0, 4.0, 0.0),  # 极强饱和（近似“硬非线性”）
    #
    #         (0.5, 2.0, 0.0),  # sigmoid 更陡，tanh 温和
    #         (2.0, 0.5, 0.0),  # tanh 更强，sigmoid 温和
    #         (1.0, 4.0, 0.0),  # sigmoid 近阶跃（更像阈值漂移项）
    #         (4.0, 1.0, 0.0),  # tanh 近符号（更像强饱和漂移项）
    #
    #         (1.0, 2.0, 0.5),  # 阈值右移：需要更大的 x 才“激活”
    #         (1.0, 2.0, -0.5),  # 阈值左移：更早“激活”
    #         (2.0, 4.0, 0.0),  # tanh+sigmoid 都偏强，但不极端
    #     ]
    #
    #     idx = idx % len(PARAMS)
    #     beta_tanh, beta_sig, theta = PARAMS[idx]
    #
    #     learning_setup['dict'] = [
    #         sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
    #         x,
    #         x ** 3,
    #         sp.tanh(beta_tanh * x),
    #         sigmoid(beta_sig * (x - theta)),
    #     ]
    #     learning_setup['dict_sympy'] = [sp.lambdify(x, e, modules='numpy') for e in learning_setup['dict']]
    #     learning_setup['c'] = np.ones(len(learning_setup['dict']))
    #
    # elif isinstance(basisType, str) and basisType.startswith('PhiPhysio'):
    #     idx = 0
    #     if '_' in basisType:
    #         try:
    #             idx = int(basisType.rsplit('_', 1)[1])
    #         except Exception:
    #             idx = 0
    #
    #     # 9 组：覆盖 温和/中等/强饱和 + 不同阈值 theta（|Δ|>=0 -> theta 非负）
    #     # (beta_tanh, beta_sig, theta)
    #     PARAMS = [
    #         (0.5, 0.5, 0.0),  # 很温和，几乎线性
    #         (1.0, 1.0, 0.0),  # 基线（你现在默认）
    #         (2.0, 2.0, 0.0),  # 强非线性，但无阈值平移
    #         (4.0, 4.0, 0.0),  # 极强饱和（更像“硬阈值/硬饱和”）
    #
    #         (1.0, 2.0, 0.1),  # 小阈值：|Δ|略大就开始明显影响
    #         (2.0, 1.0, 0.2),  # tanh 强一些，阈值略大
    #         (1.0, 4.0, 0.3),  # sigmoid 近阶跃：强调“超过阈值才耦合”
    #         (4.0, 1.0, 0.5),  # tanh 近饱和：强调幅度差的饱和效应
    #         (2.0, 4.0, 0.8),  # 较大阈值：只有差值明显大时才显著耦合
    #     ]
    #
    #     idx = idx % len(PARAMS)
    #     beta_tanh, beta_sig, theta = PARAMS[idx]
    #
    #     learning_setup['dict'] = [
    #         x,
    #         sp.tanh(beta_tanh * x),
    #         sigmoid(beta_sig * (x - theta)) - sp.Rational(1, 2),
    #     ]
    #     learning_setup['dict_sympy'] = [sp.lambdify(x, e, modules='numpy') for e in learning_setup['dict']]
    #     learning_setup['c'] = np.ones(len(learning_setup['dict']))

    elif basisType == 'B_spline':
        if df is None:
            print('wrong')
        data = df.iloc[:, 1:].values  # 形状为 (L, 161)，L为时间点数量
        # 转换为形状 (161, 1, L)
        data_transposed = data.T  # 转置为 (161, L)
        path = data_transposed[:, np.newaxis, :]  # 扩展维度为 (161, 1, L)
        X = path
        N, d, L = X.shape

        U_all = X[:, 0, :L - 1].reshape(-1)
        U_all = U_all[np.isfinite(U_all)]

        # 抽样上限（你可改，比如 200_000 或 500_000）
        max_samples = 500000
        rng = np.random.default_rng(0)

        if U_all.size > max_samples:
            idx = rng.choice(U_all.size, size=max_samples, replace=False)
            U_train = U_all[idx].astype(np.float64)
        else:
            U_train = U_all.astype(np.float64)

        def build_bspline_dict(train, K=10, degree=3,
                               clip_q=(0.005, 0.995), knot_q=(0.05, 0.95)):
            """
            U_train: 1D pooled 的训练自变量样本（例如训练段所有 x_j 拼起来）
            返回：
              splines: list[callable], 每个 callable 对应一个 B_k(x)
              knot_vector: knots
              clip_range: (u_min, u_max)
            """
            train = np.asarray(train).ravel()

            # 1) clip range（防伪迹）
            u_min, u_max = np.quantile(train, clip_q)
            Uc = np.clip(train, u_min, u_max)

            # 2) internal knots（分位数放置）
            n_int = K - (degree + 1)
            if n_int < 0:
                raise ValueError("K 必须 >= degree+1")
            if n_int == 0:
                internal = np.array([], dtype=float)
            else:
                qs = np.linspace(knot_q[0], knot_q[1], n_int)
                internal = np.quantile(Uc, qs)

            # 3) clamped knot vector
            t = np.r_[np.repeat(u_min, degree + 1), internal, np.repeat(u_max, degree + 1)]

            # 4) build K basis splines (identity coefficients)
            splines = []
            for k in range(K):
                c = np.zeros(K)
                c[k] = 1.0
                splines.append(BSpline(t, c, degree, extrapolate=False))

            return splines, t, (u_min, u_max)

        # -------------------- 用法：填充 learning_setup --------------------
        # 假设你已经从训练集 paths 里 pooled 出 U_train（所有 x_j 拼起来）
        # U_train = ...

        K = 10
        degree = 3
        splines, knot_vector, (u_min, u_max) = build_bspline_dict(U_train, K=K, degree=degree)

        # 保持“dict / dict_sympy / c”的风格：
        learning_setup['dict'] = [f'B_spline_{k}' for k in range(K)]  # 只是名字/占位
        learning_setup['dict_sympy'] = []  # 这里放 callable
        for sp_fn in splines:
            def _bk(x, sp_fn=sp_fn, u_min=u_min, u_max=u_max):
                x = np.asarray(x)
                x = np.clip(x, u_min, u_max)
                y = sp_fn(x)
                return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

            learning_setup['dict_sympy'].append(_bk)

        learning_setup['c'] = np.ones(K, dtype=float)  # 初始系数（可改）
        learning_setup['knot_vector'] = knot_vector
        learning_setup['clip_range'] = (u_min, u_max)
        learning_setup['degree'] = degree




    elif basisType == 'dandusin':
        learning_setup['dict'] = [
            sp.sin(x),
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1])

    elif basisType == 'dandux':
        learning_setup['dict'] = [
            sp.Add(1, sp.Mul(0, x, evaluate=False), evaluate=False),
            x,
        ]
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)
        learning_setup['c'] = np.array([1,1])

    elif basisType == 'tanh_zscore_5x2':
        # x 在这里默认就是 z-score 之后的变量
        thetas = [-2, -1, 0, 1, 2]  # 5个阈值（z-score）
        sms = [0.5, 1.0]  # 2种尺度 s_m

        learning_setup['dict'] = [x]
        # 10个基函数：tanh((x-theta)/s)
        for s in sms:
            for th in thetas:
                learning_setup['dict'].append(sp.tanh((x - th) / s))

        # 转 numpy 函数
        learning_setup['dict_sympy'] = []
        for i in range(len(learning_setup['dict'])):
            dict_sympy = sp.lambdify(x, learning_setup['dict'][i], modules='numpy')
            learning_setup['dict_sympy'].append(dict_sympy)

        # 系数初始化（10个）
        learning_setup['c'] = np.ones(len(learning_setup['dict']))

    # 设置核的支持范围
    learning_setup['kernelSupp'] = [0, 10]
    learning_setup['n'] = len(learning_setup['dict'])
    if basisType == 'B_spline':
        print('b')
    else:
        learning_setup['phi_kernel'],_,learning_setup['phi_kernel_sympy'] = get_kernel_from_c(learning_setup['c'], learning_setup['dict'], learning_setup['kernelSupp'])
    # 核函数的估计


    return learning_setup


