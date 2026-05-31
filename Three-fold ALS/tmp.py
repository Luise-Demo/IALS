from operator import is_not

import numpy as np


num=11
matrix=np.load(f'matrix{num}.npy')
c_vector=np.load(f'c_vector{num}.npy')
b_vector=np.load(f'b_vector{num}.npy')
A_err=np.load('A_err.npy')
B_err=np.load('b_err.npy')
C_err=np.load('c_err.npy')
condb=np.load(f'cond_b.npy')
condc=np.load(f'cond_c.npy')
condGraph=np.load(f'cond_Graph.npy')
# data_ori='../cal_on_eeg/EEG数据/HUP123_ictal_train_freq_200.npy'
# data = np.load(data_ori)
# data = data[0]
# data = data[:, :10001]
# data=data.T
# print(data[1,:])
# data=data*1e6
# print(data[1,:])


# for i in range(117):
#     for j in range(117):
#         if matrix[i,j]!=0:
#             print(f'matrix[{i},{j}]:{matrix[i,j]}')

print(matrix)
print(c_vector)
print(b_vector)
print(A_err)
print(B_err)
print(C_err)
print(condGraph)
print(condb)
print(condc)