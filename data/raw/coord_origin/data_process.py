import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 导入3D绘图模块
# import plotly.express as px

# 读取工况应力数据
stress_data = pd.read_csv(r"D:\第五篇论文代码环境\论文实验\case 2 3D Wing\Data\01.GC-FNO\stress_and_coord\JY_7.csv", sep=",")
# 读取坐标数据
coordinate_data = pd.read_csv(r"D:\第五篇论文代码环境\论文实验\case 2 3D Wing\Data\01.GC-FNO\coord_origin\coordinate_JY_7.csv", header=None)
# 读取截面内力数据
# force_data = pd.read_csv(r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\截面数据\JY\JY_7.csv", sep=",")

# coordinate_data中存在nan值没去掉
df = coordinate_data.iloc[1:].copy()
df.columns = ['node_id', 'coord_str']
df[['x', 'y', 'z']] = df['coord_str'].str.split(' ', expand=True).astype('float')
nan_rows = df['y'].isna() | df['z'].isna()

coordinate_data = df.loc[~nan_rows, ['node_id', 'coord_str']]

#%%
# 处理截面内力数据
# force_data.iloc[:, 0] = force_data.iloc[:, 0].str.replace('LC_', '', regex=False).astype('float')

# force_data.to_csv(r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\截面数据\JY\JY_7.csv", index=False)

#%%
# 筛选对应单元
mask = stress_data.iloc[:, 0] == 201
elements = stress_data.loc[mask, stress_data.columns[1]]
num_ele = len(elements)

# 均匀采样
indices = np.linspace(1, len(coordinate_data)-1, num_ele+1, dtype=int)
coordinate_data_sample = coordinate_data.iloc[indices, 1].reset_index(drop=True)

# ✅ 第一步：去掉空格并拆分成三列 (x, y, z)
coordinate_split = coordinate_data_sample.str.strip().str.split(expand=True)
coordinate_split.columns = ['x', 'y', 'z']

# ✅ 第二步：转成浮点型 numpy 数组
coordinate_array = coordinate_split.iloc[1:, :].astype(float).interpolate(method='linear', axis=0)
coordinate_array = coordinate_array.to_numpy()

# ✅ 第三步：elements 同样转为 numpy
elements = np.array(elements)

# ele单元与坐标拼合
ele_coord = np.hstack((elements.reshape(-1, 1), coordinate_array.reshape(-1, 3)))

# 读取坐标数据
np_stress_data = np.array(stress_data)

# 索引单元ID并对应坐标
df_coord = pd.DataFrame(ele_coord, columns=['ele_id', 'x', 'y', 'z'])
df_stress_data = pd.DataFrame(np_stress_data,columns=['Load_case', 'ele_id', 'component', 'stress'])

df_merge = pd.merge(df_stress_data, df_coord, on=['ele_id'], how='left')
# print(df_merge.head())
df_merge = df_merge.interpolate(method='linear', axis=0)
data_merge = df_merge.to_numpy()

final_data = data_merge[:, [0, 3,4,5,6]]

# np.savetxt(r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\stress_and_coord\ZJS_10_processed.csv", final_data, delimiter=",")


# 绘制三维散点图
fig = plt.figure()
ax = plt.axes(projection='3d')

ax.scatter(df_coord.to_numpy()[:, 1], df_coord.to_numpy()[:, 2], df_coord.to_numpy()[:, 3], c='r', marker='.')
ax.view_init(elev=30, azim=120)  # elev仰角, azim方位角

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.show()