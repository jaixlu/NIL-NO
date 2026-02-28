# DeepONet 模型预测使用说明

## 概述
本系统实现了基于DeepONet的应力场预测和危险程度排序功能，包括模型训练、保存和预测三个主要部分。

## 文件结构
```
02.DeepONet/
├── deeponet.py          # 训练脚本（已添加模型保存功能）
├── predict.py           # 预测脚本
├── test_predict.py       # 测试脚本
├── utilities3.py        # 工具函数
└── README_prediction.md  # 使用说明
```

## 使用流程

### 1. 模型训练和保存
运行训练脚本会自动保存模型权重和参数：
```bash
python deeponet.py
```

**保存的文件包括：**
- `model_weights.pth`: 模型权重和所有必要参数
- `DeepONet_pre.mat`: 预测结果和危险程度排序
- `danger_ranking.csv`: 危险程度排序结果（CSV格式）

### 2. 模型预测
使用训练好的模型对新数据进行预测：
```bash
python predict.py
```

**预测功能包括：**
- 加载训练好的模型
- 对新数据进行归一化处理
- 进行应力场预测
- 计算危险程度排序
- 保存预测结果

### 3. 测试功能
运行测试脚本验证系统状态：
```bash
python test_predict.py
```

## 模型保存内容

训练脚本会保存以下信息到 `model_weights.pth`：

```python
{
    'model_state_dict': net.state_dict(),           # 模型权重
    'norm_y_mean': norm_y.a,                        # 输出归一化参数
    'norm_y_std': norm_y.b,
    'norm_x_mean': norm_x.a,                        # 输入归一化参数
    'norm_x_std': norm_x.b,
    'norm_o_mean': norm_o.a,                        # 坐标归一化参数
    'norm_o_std': norm_o.b,
    'n_t': n_t,                                     # 输入维度
    'num_nodes': dataO.shape[0],                    # 节点数
    'network_config': {                             # 网络配置
        'branch_layers': [n_t, 512, 512, 128],
        'trunk_layers': [3, 512, 512, 512, 128],
        'activation': 'relu',
        'initializer': 'Glorot normal'
    }
}
```

## 预测结果

预测脚本会生成以下文件：

### 1. `prediction_results.mat`
包含完整的预测结果：
- `y_pred`: 预测的应力场数据
- `x_input`: 输入数据
- `nodes`: 节点坐标
- `case_ids`: 工况ID
- `danger_scores`: 危险分数
- `sorted_indices`: 排序索引
- `sorted_scores`: 排序后的分数
- `sorted_case_ids`: 排序后的工况ID

### 2. `danger_ranking.csv`
危险程度排序表格，包含：
- `case_id`: 工况ID
- `original_index`: 原始索引
- `ranking`: 危险程度排名
- `danger_score`: 危险分数
- `max_stress`: 最大应力值
- `mean_stress`: 平均应力值

## 危险程度计算

危险程度分数基于以下阈值和权重计算：
- 阈值: [600, 500, 400, 300, 200, 150, 100, 40]
- 权重: [0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1]

分数越高表示工况越危险。

## 注意事项

1. **数据格式**: 确保新数据格式与训练数据一致
2. **模型路径**: 检查 `predict.py` 中的模型路径是否正确
3. **设备兼容**: 预测脚本会自动检测GPU/CPU设备
4. **内存使用**: 大批量预测时注意内存使用情况

## 故障排除

### 常见问题

1. **模型文件不存在**
   - 确保先运行训练脚本
   - 检查模型保存路径

2. **数据格式不匹配**
   - 检查输入数据维度
   - 确保数据格式与训练时一致

3. **归一化参数错误**
   - 确保使用训练时的归一化参数
   - 检查数据预处理步骤

### 调试建议

1. 运行 `test_predict.py` 检查系统状态
2. 检查控制台输出的错误信息
3. 验证数据文件路径和格式
4. 确认模型权重文件完整性

## 扩展功能

### 自定义危险程度计算

可以修改 `compute_stress_feature` 函数中的阈值和权重：

```python
def compute_stress_feature(stress_data, 
                          thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
                          ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1]):
    # 自定义阈值和权重
    pass
```

### 批量预测

可以修改 `predict.py` 支持批量处理多个数据文件：

```python
# 支持多个数据文件
data_files = ["data1.mat", "data2.mat", "data3.mat"]
for data_file in data_files:
    predict_stress(model, model_info, data_file, device, save_path)
```
