clc
close all
clear

force_path = "D:\第五篇论文代码环境\数据集建立\截面数据\JY";
coord_stress_path = "D:\第五篇论文代码环境\数据集建立\粗网格应力数据\JY";

file_F = "D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\force\ZJS_3.csv";
file_CS = "D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\stress_and_coord\ZJS_3_processed.csv";

data_stack = [];
sample_F_C = [];
sample_coord_x = [];
sample_coord_y = [];
sample_stress = [];
Load_case_num = 160;

for flie_num = 1:length(file_F)

    temp_sample_F_C = [];
    temp_sample_coord_x = [];
    temp_sample_coord_y = [];
    temp_sample_stress = [];

    % file_F_path = fullfile(force_path,file_F(flie_num).name);
    % file_CS_path = fullfile(coord_stress_path,file_CS(flie_num).name);
    temp_force_data = readtable(file_F);
    temp_force_data(:,2:end) = normalize(temp_force_data(:,2:end),'range');%归一化处理
    temp_coord_stress_data = readtable(file_CS);
    max_stress = table2array(max(temp_coord_stress_data(:,2)));%反归一化用
    min_stress = table2array(min(temp_coord_stress_data(:,2)));%反归一化用
    range_vals = max_stress - min_stress;  % 数据的范围
    temp_coord_stress_data(:,2:end) = normalize(temp_coord_stress_data(:,2:end),'range');%归一化处理


    for load_case = 1:Load_case_num
        load_case_ID = 200+load_case;
        load_case_index1 = table2array(temp_force_data(:,1)==load_case_ID);
        load_case_index2 = table2array(temp_coord_stress_data(:,1)==load_case_ID);

        temp_force = table2array(temp_force_data(load_case_index1,2:end));        %截面内力
        temp_stress = table2array(temp_coord_stress_data(load_case_index2,2));    %应力
        temp_coord_x = table2array(temp_coord_stress_data(load_case_index2,3));   %x坐标
        temp_coord_y = table2array(temp_coord_stress_data(load_case_index2,5));   %y坐标
        
        %边界条件处理
        weight_force = temp_force .* (temp_stress*100 / sum(temp_stress)) ;
        F_c = 0.5*weight_force(:,end-1) + 0.5*weight_force(:,end);

        % 规则化网格
        vec = rand(1,length(temp_stress));
        num_points = 200;
        % 使用 linspace 均匀选择 200 个点
        indices = round(linspace(1, length(vec), num_points));
        
        grid_temp_F_c = F_c(indices,:);
        grid_temp_stress = temp_stress(indices,:);       %规则化应力
        grid_temp_coord_x = temp_coord_x(indices,:);     %规则化x坐标
        grid_temp_coord_y = temp_coord_y(indices,:);     %规则化y坐标

        temp_sample_F_C = [temp_sample_F_C;grid_temp_F_c'];%这里会报错
        temp_sample_stress = [temp_sample_stress;grid_temp_stress'];
        temp_sample_coord_x = [temp_sample_coord_x;grid_temp_coord_x'];
        temp_sample_coord_y = [temp_sample_coord_y;grid_temp_coord_y'];  

    end
    sample_F_C = [sample_F_C;temp_sample_F_C];
    sample_coord_x = [sample_coord_x;temp_sample_coord_x];
    sample_coord_y = [sample_coord_y;temp_sample_coord_y];
    sample_stress = [sample_stress;temp_sample_stress];
end

% 数据接口处理
xx = sample_coord_x;
yy = sample_coord_y;
f_bc = sample_F_C;
u_field = sample_stress;

% ==================================================
% 数据后处理：将不规则网格数据插值到规则网格
% ==================================================
num = height(xx);
% 创建规则网格 [0,1]×[0,1]，步长0.01
[xq,yq] = meshgrid(0.005:.005:1, 0.005:.005:1);
N = length(xq);  % 200

% 初始化输出数组
sol = zeros(num,N,N);         % 解场
boundCoeff = zeros(num,N,N);  % 边界系数
coord_x = zeros(num,N,N);     % x坐标
coord_y = zeros(num,N,N);     % y坐标

% 对每个样本进行插值处理
for i = 1:num
    % 当前样本的解
    v = u_field(i, :)';
    
    % 创建插值函数：从不规则网格插值到规则网格
    func_data = scatteredInterpolant(xx(i,:)',yy(i,:)',v,'linear','nearest');
    
    % 在规则网格上插值
    vq = func_data(xq,yq);
    
    % 存储插值后的解
    sol(i,:,:) = vq;
    
    % 处理边界条件：将1D边界条件扩展到2D网格
    bound = f_bc(i,:)';
    boundCoeff(i,:,:) = repmat(bound,[1,200])';
    
    % 存储坐标网格
    coord_x(i,:,:) = xq;
    coord_y(i,:,:) = yq;
end

% 保存最终用于FNO训练的数据
save('Darcy_Triangular_FNO_2','boundCoeff', 'coord_x', 'coord_y', 'sol',"range_vals","min_stress");