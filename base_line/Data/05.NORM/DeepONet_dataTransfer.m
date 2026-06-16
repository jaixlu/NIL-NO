clc; close all; clear;

%% NROM/NORM Exp2 data transfer (方案A：每个截面一个 .mat)
% 输出字段（严格）：
%   nodes     : (Np,3)
%   stress    : (160,Np)
%   force_data: (160,1+d)  (第1列 Load_case_ID)
%   force     : (160,d)    = force_data(:,2:end) （不做额外计算）
%
% 文件读取规则：
%   stress_and_coord/JY_{sec}_processed.csv
%   force/JY_{sec}.csv
% sec 按 1..7 顺序处理并输出

%% -------- 修改这里：原始数据目录 --------
stress_coord_dir = "D:\第六篇论文代码及文献\论文实验\实验1-固定几何同分布以及OOD外推实验\base_line\Data\raw\stress_and_coord";
force_dir        = "D:\第六篇论文代码及文献\论文实验\实验1-固定几何同分布以及OOD外推实验\base_line\Data\raw\force";

%% -------- 修改这里：输出目录 --------
out_dir = "D:\第六篇论文代码及文献\论文实验\实验2-跨几何LOFO-Kshot\base_line\Data\05.NORM";
if ~exist(out_dir, "dir")
    mkdir(out_dir);
end

sections = 1:7;
Load_num = 160;
case_offset = 200;  % Load_case_ID = 200 + i (i=1..160)

for sec = sections
    fprintf("\n========== Export sec %d ==========\n", sec);

    coord_stress_path = fullfile(stress_coord_dir, sprintf("JY_%d_processed.csv", sec));
    force_path        = fullfile(force_dir,        sprintf("JY_%d.csv", sec));

    if ~isfile(coord_stress_path)
        error("coord_stress_path not found: %s", coord_stress_path);
    end
    if ~isfile(force_path)
        error("force_path not found: %s", force_path);
    end

    force_all = table2array(readtable(force_path));           % (Nrow, 1+d)
    coord_stress_data = table2array(readtable(coord_stress_path));

    %% 1) 选择节点数最多的工况作为“统一节点模板”
    node_num = zeros(1, Load_num);
    for i = 1:Load_num
        Load_case_ID = case_offset + i;
        idx = (coord_stress_data(:,1) == Load_case_ID);
        node_num(i) = sum(idx);
    end
    [~, max_idx] = max(node_num);
    template_case_id = case_offset + max_idx;
    fprintf("Template case_id = %d, Np = %d\n", template_case_id, max(node_num));

    %% 2) 取模板工况的 nodes
    idx_tpl = (coord_stress_data(:,1) == template_case_id);
    nodes = coord_stress_data(idx_tpl, 3:end);  % 原脚本就是 3:end

    if size(nodes,2) ~= 3
        warning("nodes has %d columns (expected 3). Please check csv format.", size(nodes,2));
    end

    % 用 nodes 的第1列作为 key（严格沿用你原脚本逻辑）
    index_key = nodes(:,1);
    Np = size(nodes,1);

    %% 3) 分配输出
    % force_data：保持原始force_all整行（含 Load_case_ID）
    d_all = size(force_all,2) - 1;
    if d_all <= 0
        error("force csv format invalid: expect case_id + features.");
    end

    force_data = nan(Load_num, size(force_all,2));
    force = nan(Load_num, d_all);
    stress = zeros(Load_num, Np);

    %% 4) 遍历160工况：force + stress 对齐补齐
    for i = 1:Load_num
        Load_case_ID = case_offset + i;

        % ---- force_data / force：不做任何额外计算（满足你的要求）
        idx_force = (force_all(:,1) == Load_case_ID);
        if any(idx_force)
            row = force_all(find(idx_force,1,'first'), :);
        else
            row = nan(1, size(force_all,2));
            row(1) = Load_case_ID;
        end
        force_data(i,:) = row;
        force(i,:) = row(2:end);

        % ---- stress：沿用你原脚本的 [2,3] 列来对齐（stress_val + key）
        idx_stress = (coord_stress_data(:,1) == Load_case_ID);
        temp_coor_stress = coord_stress_data(idx_stress, [2,3]);  % [stress, key]

        % 用 key 匹配模板 index_key
        [~, locb] = ismember(temp_coor_stress(:,2), index_key);

        % 原脚本：locb==0 置 1（保持一致，保证能跑）
        locb(locb==0) = 1;

        % 把应力写到对齐后的数组
        aligned = zeros(Np,1);
        aligned(locb) = temp_coor_stress(:,1);
        stress(i,:) = aligned';
    end
    nodes_coord = nodes; % 假设节点为 Nx3
    elements = delaunayTriangulation(nodes_coord(:,1), nodes_coord(:,2), nodes_coord(:,3));
    elements = elements.ConnectivityList;

    %% 5) 保存 per-section mat（严格四字段）
    out_path = fullfile(out_dir, sprintf("NROM_dataTransfer_sec%d.mat", sec));
    save(out_path, "nodes", "force", "force_data", "stress","elements", "-v7");
    fprintf("Saved: %s\n", out_path);
end

fprintf("\nAll sections exported to: %s\n", out_dir);
