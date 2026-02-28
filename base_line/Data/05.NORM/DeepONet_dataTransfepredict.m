clc
close all
clear

% force_path = "D:\第五篇论文代码环境\数据集建立\截面数据\JY";
% coord_stress_path = "D:\第五篇论文代码环境\数据集建立\粗网格应力数据\JY";
% 
% file_F = dir(fullfile(force_path,"JY_*.csv"));
% file_CS = dir(fullfile(coord_stress_path,"JY_*_processed.csv"));

coord_stress_path = "D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\stress_and_coord\ZJS_1_processed.csv";
force_path = "D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\force\ZJS_1.csv";

force_data = table2array(readtable(force_path));
coord_stress_data = table2array(readtable(coord_stress_path));
Load_num = 160;


% 选择节点数量最多的工况
node_num = [];
for i = 1:Load_num
    Load_case_ID = 200+i;
    Load_stress_index = (coord_stress_data(:,1)==Load_case_ID);
    len = sum(Load_stress_index);

    node_num = [node_num,len];
end
[~,max_node] = max(node_num);
Load_case_name = 200+max_node;%具有节点数最多的工况

stress = [];
force = [];
for i = 1:Load_num
    Load_case_ID = 200+i;
    Load_force_index = (force_data(:,1)==Load_case_ID);
    Load_stress_index = (coord_stress_data(:,1)==Load_case_ID);
    
    G_index = (coord_stress_data(:,1)==Load_case_name);
    G_nodes = coord_stress_data(G_index,3:end);%索引第一个工况对应节点，使用坐标索引对应应力值
    index_node = G_nodes(:,1);%用于索引的节点坐标
    index_node(:,2) = 0;%开拓第二列用于储存应力

    temp_coor_stress = coord_stress_data(Load_stress_index,[2,3]);
    [lia,locb] = ismember(temp_coor_stress(:,2),index_node(:,1));%索引当前工况在整体工况的位置
    locb(find(locb==0)) = 1;
    index_node(locb,2) = temp_coor_stress(:,1);% 将当前工况坐标对应

    temp_stress = index_node(:,2);
    temp_force = force_data(Load_force_index,2:end);
    %边界条件处理
    weight_force = temp_force .* (temp_stress*100 / sum(temp_stress)) ;
    F_c(i,:,1) = weight_force(:,end-1);
    F_c(i,:,2) = weight_force(:,end);

    stress = [stress;temp_stress'];
    force = F_c;
    nodes = G_nodes;
end
nodes_coord = nodes; % 假设节点为 Nx3
elements = delaunayTriangulation(nodes_coord(:,1), nodes_coord(:,2), nodes_coord(:,3));
elements = elements.ConnectivityList;
save('DeepONet_dataTransfer_2.mat', 'nodes', 'force', 'stress', 'elements');



