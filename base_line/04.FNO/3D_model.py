import pyvista as pv
import numpy as np
import pandas as pd


def create_wing_visualization():
    # 1. 读取数据
    print("正在读取数据...")
    file_path = r"D:\第五篇论文代码环境\战斗机-先进多功能战斗机\Wing_coordinate_xyz.csv"

    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        print(f"读取文件错误: {e}")
        return

    print(f"数据形状: {data.shape}")

    # 2. 提取坐标数据并标准化
    if 'x' in data.columns and 'y' in data.columns and 'z' in data.columns:
        points = data[['x', 'y', 'z']].values
    else:
        points = data.iloc[:, 1:4].values

    print(f"原始坐标范围:")
    print(f"X: {points[:, 0].min():.2f} ~ {points[:, 0].max():.2f}")
    print(f"Y: {points[:, 1].min():.2f} ~ {points[:, 1].max():.2f}")
    print(f"Z: {points[:, 2].min():.2f} ~ {points[:, 2].max():.2f}")

    # 标准化坐标到合理范围
    points_centered = points - points.mean(axis=0)
    points_normalized = points_centered / np.abs(points_centered).max()

    print(f"标准化后坐标范围:")
    print(f"X: {points_normalized[:, 0].min():.2f} ~ {points_normalized[:, 0].max():.2f}")

    # 3. 生成模拟应力数据
    np.random.seed(42)
    stress_values = np.random.normal(100, 30, len(points))
    stress_values = np.abs(stress_values)

    # 4. 创建PyVista点云
    print("创建点云...")
    point_cloud = pv.PolyData(points_normalized)
    point_cloud["stress"] = stress_values

    # 5. 使用更稳健的重建方法
    print("进行表面重建...")

    # 初始化mesh为点云，确保有应力数据
    mesh = point_cloud

    # 方法1: 先尝试简单的凸包重建
    try:
        hull = point_cloud.convex_hull()
        # 将应力数据插值到凸包上
        hull = hull.interpolate(point_cloud, radius=0.5, strategy='closest_point')
        mesh = hull
        print("使用凸包重建成功")
    except Exception as e:
        print(f"凸包重建失败: {e}")

        # 方法2: 使用Delaunay 2D（适合平面投影）
        try:
            # 投影到XY平面进行2D三角化
            points_2d = points_normalized[:, :2]  # 只取X,Y坐标
            mesh_2d = pv.PolyData(points_2d)
            mesh_2d["stress"] = stress_values

            # 2D Delaunay三角化
            delaunay_2d = mesh_2d.delaunay_2d()

            # 将2D网格转换为3D，使用原始Z坐标
            if delaunay_2d.n_cells > 0:  # 使用n_cells替代n_faces
                # 获取2D网格的面
                faces = delaunay_2d.faces.reshape(-1, 4)[:, 1:4]  # 提取三角形面

                # 创建3D网格
                vertices_3d = points_normalized
                mesh_3d = pv.PolyData(vertices_3d, faces)
                mesh_3d["stress"] = stress_values
                mesh = mesh_3d
                print("使用2D Delaunay三角化成功")
        except Exception as e2:
            print(f"2D Delaunay三角化失败: {e2}")

            # 方法3: 直接使用点云显示
            print("使用点云模式显示")
            mesh = point_cloud

    # 6. 确保mesh有应力数据
    if "stress" not in mesh.array_names:
        print("警告: 重建的网格没有应力数据，使用点云数据")
        mesh = point_cloud

    print(f"最终网格信息:")
    print(f"点数: {mesh.n_points}")
    print(f"单元数: {mesh.n_cells}")  # 使用n_cells替代n_faces
    print(f"可用数据数组: {mesh.array_names}")

    # 7. 可视化
    print("创建可视化...")
    plotter = pv.Plotter(window_size=[1200, 800])

    # 根据网格类型选择不同的可视化方法
    if mesh.n_cells > 0:  # 使用n_cells替代n_faces
        # 有面的网格
        plotter.add_mesh(mesh,
                         scalars="stress",
                         cmap="jet",
                         show_edges=False,
                         smooth_shading=True)
    else:
        # 点云
        plotter.add_points(mesh,
                           scalars="stress",
                           cmap="jet",
                           point_size=3,
                           render_points_as_spheres=True)

    plotter.add_scalar_bar(title="应力值 (MPa)")
    plotter.set_background("white")
    plotter.add_title("战斗机机翼应力分布", font_size=20, color="black")
    plotter.add_axes()

    plotter.show()


if __name__ == "__main__":
    create_wing_visualization()