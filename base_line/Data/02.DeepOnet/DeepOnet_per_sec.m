clc; close all; clear;

%% DeepONet baseline (Exp2 / M3): per-section .mat exporter (方案A)
% 目标：把 7 个截面分别导出为 7 个 .mat 文件，每个文件包含：
%   nodes     : (Np,3)   节点坐标（该截面统一节点集）
%   stress    : (Ns,Np)  每个工况的节点应力（已对齐到统一节点集）
%   force_data: (Ns,1+d) 原始载荷表（第1列为 Load_case_ID，其余为力/力矩等）
%   force     : (Ns,d)   直接取 force_data(:,2:end)，不做额外计算
%
% 注意：
% 1) 这里保留原脚本“选节点最多的工况作为统一节点集”的逻辑（用于补齐缺失节点）。
% 2) 移除了原脚本的 force 二次处理（weight_force / F_c），以“最终字段”为准。
% 3) 每个截面一个 .mat，允许不同截面拥有不同节点数 Np（这正是方案A）。

%% ----------------------------
% 你只需要改这里的路径
%% ----------------------------

% 你的原始目录（文件都在一起，命名按数字 1-7）
stress_coord_dir = "D:\第六篇论文代码及文献\论文实验\实验1-固定几何同分布以及OOD外推实验\base_line\Data\raw\stress_and_coord";
force_dir        = "D:\第六篇论文代码及文献\论文实验\实验1-固定几何同分布以及OOD外推实验\base_line\Data\raw\force";

% 输出目录（每个截面一个 .mat）
out_dir = "D:\第六篇论文代码及文献\论文实验\实验2-跨几何LOFO-Kshot\base_line\Data\02.DeepOnet";
if ~exist(out_dir, "dir")
    mkdir(out_dir);
end

% 7 个截面编号（按顺序 1->7）
sections = 1:7;

% 工况数量与编号规则（与你原脚本一致）
Load_num = 160;
case_offset = 200;     % Load_case_ID = 200 + i (i=1..Load_num)

%% ----------------------------
% 主循环：逐截面导出
%% ----------------------------

for sec = sections
    fprintf("\n========== Export section %d ==========\n", sec);

    coord_stress_path = fullfile(stress_coord_dir, sprintf("JY_%d_processed.csv", sec));
    force_path        = fullfile(force_dir,        sprintf("JY_%d.csv", sec));

    if ~isfile(coord_stress_path)
        error("coord_stress_path not found: %s", coord_stress_path);
    end
    if ~isfile(force_path)
        error("force_path not found: %s", force_path);
    end

    % 读取原始数据
    force_data_all = table2array(readtable(force_path));
    coord_stress_data = table2array(readtable(coord_stress_path));

    % ----------------------------
    % 1) 选择“节点数量最多”的工况作为统一节点集（与原脚本一致）
    % ----------------------------
    node_num = zeros(1, Load_num);
    for i = 1:Load_num
        Load_case_ID = case_offset + i;
        idx_stress = (coord_stress_data(:,1) == Load_case_ID);
        node_num(i) = sum(idx_stress);
    end

    [~, max_idx] = max(node_num);
    Load_case_name = case_offset + max_idx;  % 节点数最多的工况
    fprintf("Max-node case_id = %d, Np = %d\n", Load_case_name, max(node_num));

    % 取该工况的节点坐标作为统一节点集
    idx_geo = (coord_stress_data(:,1) == Load_case_name);
    G_nodes = coord_stress_data(idx_geo, 3:end);   % 期望为 (Np,3)
    nodes = G_nodes;

    if size(nodes,2) ~= 3
        warning("nodes has %d columns (expected 3). Please check coord_stress csv format.", size(nodes,2));
    end

    % 用于对齐的 key（沿用原脚本：用 nodes 的第1列作为索引 key）
    index_key = G_nodes(:,1);
    index_node = index_key;
    index_node(:,2) = 0;  % 第2列用于临时存 stress（与原脚本一致写法）

    Np = size(G_nodes,1);

    % ----------------------------
    % 2) 预分配输出：stress (Ns,Np), force_data (Ns,1+d), force (Ns,d)
    % ----------------------------
    d_all = size(force_data_all, 2) - 1;  % 除去 case_id 的维度
    if d_all <= 0
        error("force_data csv seems invalid: expect at least 2 columns (case_id + features).");
    end

    stress = zeros(Load_num, Np);
    force_data = zeros(Load_num, size(force_data_all,2));
    force = zeros(Load_num, d_all);

    % ----------------------------
    % 3) 遍历每个工况：对齐 stress 到统一节点集，并按顺序整理 force_data/force
    % ----------------------------
    for i = 1:Load_num
        Load_case_ID = case_offset + i;

        % ---- force_data（按 Load_case_ID 找对应行）
        idx_force = (force_data_all(:,1) == Load_case_ID);
        temp_force_row = force_data_all(idx_force, :);

        if isempty(temp_force_row)
            % 若缺失则填 NaN，避免 silent 错位
            temp_force_row = nan(1, size(force_data_all,2));
            temp_force_row(1) = Load_case_ID;
        elseif size(temp_force_row,1) > 1
            % 若出现重复行，默认取第一行（也可改成平均/报错）
            temp_force_row = temp_force_row(1,:);
        end
        force_data(i,:) = temp_force_row;
        force(i,:) = temp_force_row(2:end);  % 不做任何额外计算

        % ---- stress：把当前工况的应力按 key 对齐到统一节点集
        idx_stress = (coord_stress_data(:,1) == Load_case_ID);

        % 原脚本使用 [2,3] 两列：第2列为应力，第3列为“可索引坐标/ID”
        temp_coor_stress = coord_stress_data(idx_stress, [2,3]);

        % 按原脚本逻辑：用第3列作为 key（与 index_key 匹配）
        [~, locb] = ismember(temp_coor_stress(:,2), index_key);

        % 下面两行严格复刻原脚本的“locb==0 -> 置为1”写法
        locb(locb==0) = 1;
        index_node(:,2) = 0;
        index_node(locb,2) = temp_coor_stress(:,1);

        temp_stress = index_node(:,2);
        stress(i,:) = temp_stress';
    end

    % ----------------------------
    % 4) 保存 per-section mat
    % ----------------------------
    out_path = fullfile(out_dir, sprintf("DeepONet_dataTransfer_sec%d.mat", sec));
    save(out_path, "nodes", "force", "force_data", "stress", "-v7");
    fprintf("Saved: %s\n", out_path);
end

fprintf("\nAll sections exported to: %s\n", out_dir);
