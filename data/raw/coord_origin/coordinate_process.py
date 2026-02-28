import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 读取坐标数据
coordinate_data = pd.read_csv(r"D:\第五篇论文代码环境\歼35A+战斗机光滑款\Wing_coordinate.csv", header=None)

# 处理数据 - 创建DataFrame并处理NaN值
df = coordinate_data.iloc[1:].copy()
df.columns = ['node_id', 'coord_str']

# 处理coord_str列 - 使用.str方法处理Series
df[['x', 'y', 'z']] = df['coord_str'].str.strip().str.split(' ', expand=True).astype('float')

# 移除包含NaN的行
nan_rows = df['y'].isna() | df['z'].isna()
df_clean = df.loc[~nan_rows].copy()

# 如果需要插值处理（如果还有NaN的话）
df_clean[['x', 'y', 'z']] = df_clean[['x', 'y', 'z']].interpolate(method='linear', axis=0)

# 创建最终的坐标DataFrame，包含列名
df_coord = df_clean[['node_id', 'x', 'y', 'z']].astype(float)
df_coord.columns = ['node_id', 'x', 'y', 'z']  # 确保列名正确

# 使用pandas的to_csv方法保存，包含列名
df_coord.to_csv(r"D:\第五篇论文代码环境\歼35A+战斗机光滑款\Wing_coordinate_xyz.csv", index=False)

print("数据处理完成！")
print(f"处理后的数据形状: {df_coord.shape}")
print(f"列名: {df_coord.columns.tolist()}")
print(f"前5行数据:\n{df_coord.head()}")