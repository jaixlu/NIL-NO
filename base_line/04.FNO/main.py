"""
@author: Somdatta Goswami
This file is the Fourier Neural Operator for 2D Darcy Problem that has a notch in the domain.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import matplotlib.pyplot as plt

import os
import time
import operator
from functools import reduce
from functools import partial
from timeit import default_timer
from utilities3 import *  # 自定义工具函数
import scipy
from plotting import *    # 自定义绘图函数
import time
import sys
import operator
from functools import reduce
from functools import partial

from timeit import default_timer
from utilities3 import *

print("\n=============================")
print("torch.cuda.is_available(): " + str(torch.cuda.is_available()))
if torch.cuda.is_available():
    print("torch.cuda.get_device_name(0): " + str(torch.cuda.get_device_name(0)))
print("=============================\n")

np.random.seed(0)  # 设置随机种子保证可重复性

################################################################
# fourier layer - 傅里叶层
################################################################
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()

        """
        2D傅里叶层：进行FFT、线性变换和逆FFT
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 # 傅里叶模态数量，最多 floor(N/2) + 1
        self.modes2 = modes2

        # 权重初始化
        self.scale = (1 / (in_channels * out_channels))
        # 复数权重参数 - 处理低频模态
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype = torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype = torch.cfloat))

    # 复数乘法
    def compl_mul2d(self, a, b):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        op = torch.einsum("bixy,ioxy->boxy",a,b)
        return op

    def forward(self, x):
        batchsize = x.shape[0]
        # 计算2D实数快速傅里叶变换
        x_ft = torch.fft.rfft2(x)  # 输出形状: [batch, channel, H, W//2+1]

        # 在傅里叶空间相乘相关模态
        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)
        # 处理低频部分（开始部分）
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        # 处理低频部分（结束部分）
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # 逆FFT回到物理空间
        x = torch.fft.irfft2(out_ft,s=(x.size(-2),x.size(-1)))
        return x

class SimpleBlock2d(nn.Module):
    def __init__(self, modes1, modes2,  width):
        super(SimpleBlock2d, self).__init__()

        """
        整体网络结构：
        1. 通过self.fc0将输入提升到期望的通道维度
        2. 4层积分算子 u' = (W + K)(u)
           W由self.w定义（1D卷积）；K由self.conv定义（傅里叶卷积）
        3. 通过self.fc1和self.fc2从通道空间投影到输出空间
        
        输入：系数函数和位置 (a(x, y), x, y)
        输入形状: (batchsize, x=s, y=s, c=3)
        输出：解
        输出形状: (batchsize, x=s, y=s, c=1)
        """

        self.modes1 = modes1  # x方向傅里叶模态数
        self.modes2 = modes2  # y方向傅里叶模态数
        self.width = width    # 网络宽度（通道数）
        self.fc0 = nn.Linear(3, self.width) # 输入通道为3: (a(x, y), x, y)

        # 4个傅里叶卷积层
        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)

        # 4个1D卷积层（用于残差连接）
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)

        # 输出层
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

        self.bn0 = nn.BatchNorm2d(self.width)

    def forward(self, x):
        batchsize = x.shape[0]
        size_x, size_y = x.shape[1], x.shape[2]  # 空间维度大小

        # 输入变换：[batch, x, y, 3] -> [batch, x, y, width]
        x = self.fc0(x)
        # 维度重排：[batch, x, y, width] -> [batch, width, x, y]
        x = x.permute(0, 3, 1, 2)

        # 第1个FNO层：傅里叶卷积 + 1D卷积 + 残差连接 + ReLU激活
        x1 = self.conv0(x)  # 傅里叶卷积
        # 1D卷积：需要先reshape为[batch, width, x*y]再卷积，然后reshape回来
        x2 = self.w0(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2  # 残差连接
        x = self.bn0(x)
        x = F.relu(x)  # 激活函数

        # 第2个FNO层
        x1 = self.conv1(x)
        x2 = self.w1(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = self.bn0(x)
        x = F.relu(x)

        # 第3个FNO层
        x1 = self.conv2(x)
        x2 = self.w2(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = self.bn0(x)
        x = F.relu(x)

        # 第4个FNO层（没有ReLU激活）
        x1 = self.conv3(x)
        x2 = self.w3(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2

        # 输出层处理
        x = x.permute(0, 2, 3, 1)  # [batch, width, x, y] -> [batch, x, y, width]
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)  # [batch, x, y, 1]
        return x

class Net2d(nn.Module):
    def __init__(self, modes, width):
        super(Net2d, self).__init__()

        """
        包装函数 - 包含一个SimpleBlock2d
        """

        self.conv1 = SimpleBlock2d(modes, modes,  width)

    def forward(self, x):
        x = self.conv1(x)
        return x.squeeze()  # 移除最后一个维度 [batch, x, y, 1] -> [batch, x, y]

    def count_params(self):
        """计算模型参数数量"""
        c = 0
        for p in self.parameters():
            c += reduce(operator.mul, list(p.size()))
        return c

def FNO_main(save_index):
    """
    FNO主函数

    参数:
    save_index : 保存文件夹的索引，用于区分不同实验
    """
    ################################################################
    # 配置参数
    ################################################################
    PATH = '../Data/04.FNO-data/Darcy_Triangular_FNO.mat'  # 数据文件路径

    ntrain = 500  # 训练样本数
    ntest = 160    # 测试样本数

    batch_size = 1     # 批次大小
    learning_rate = 0.001  # 学习率0.001

    epochs = 500    # 训练轮数
    step_size = 100 # 学习率调整步长
    gamma = 0.5     # 学习率衰减系数

    # 降采样参数
    r = 2   # 降采样率2
    h = int(((200 - 1)/r) + 1)  # 降采样后的尺寸计算: (100-1)/2 + 1 = 50
    s = h   # 网格尺寸 = 50

    # 网络参数
    modes = 16   # 傅里叶模态数8
    width = 32  # 网络宽度32

    ################################################################
    # 加载数据和数据预处理
    ################################################################
    reader = MatReader(PATH)  # 自定义MAT文件读取器

    # 加载训练数据并进行降采样 [::r, ::r] 表示每隔r个点取一个点
    # 原始数据: 101x101网格 -> 降采样后: 50x50网格
    x_train = reader.read_field('boundCoeff')[:ntrain,::r,::r][:,:s,:s]  # 边界系数场
    y_train = reader.read_field('sol')[:ntrain,::r,::r][:,:s,:s]         # 解场
    grid_x_train = reader.read_field('coord_x')[:ntrain,::r,::r][:,:s,:s] # x坐标场
    grid_y_train = reader.read_field('coord_y')[:ntrain,::r,::r][:,:s,:s] # y坐标场

    # 重新加载文件并读取测试数据
    reader.load_file(PATH)
    x_test = reader.read_field('boundCoeff')[ntrain:ntrain+ntest,::r,::r][:,:s,:s]
    y_test = reader.read_field('sol')[ntrain:ntrain+ntest,::r,::r][:,:s,:s]
    grid_x_test = reader.read_field('coord_x')[ntrain:ntrain+ntest,::r,::r][:,:s,:s]
    grid_y_test = reader.read_field('coord_y')[ntrain:ntrain+ntest,::r,::r][:,:s,:s]

    # ========== 构建输入特征 ==========
    # 训练数据构建
    grid_x_train = grid_x_train.reshape(ntrain, s, s, 1)  # 重塑为 [1900, 50, 50, 1]
    grid_y_train = grid_y_train.reshape(ntrain, s, s, 1)  # 重塑为 [1900, 50, 50, 1]
    x_train = x_train.reshape(ntrain, s, s, 1)            # 重塑为 [1900, 50, 50, 1]
    # 拼接三个通道: [边界系数, x坐标, y坐标] -> [1900, 50, 50, 3]
    x_train = torch.cat([x_train, grid_x_train, grid_y_train], dim = -1)

    # 测试数据构建（同样处理）
    grid_x_test = grid_x_test.reshape(ntest, s, s, 1)
    grid_y_test = grid_y_test.reshape(ntest, s, s, 1)
    x_test = x_test.reshape(ntest, s, s, 1)
    x_test = torch.cat([x_test, grid_x_test, grid_y_test], dim = -1)

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                              batch_size=batch_size, shuffle=True)

    # 用于计算整个训练集L2损失的数据加载器（一次性加载所有训练数据）
    train_loader_L2 = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                                 batch_size=ntrain, shuffle=False)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                             batch_size=batch_size, shuffle=False)

    ################################################################
    # 训练和评估
    ################################################################
    model = Net2d(modes, width).cuda()  # 创建模型并移动到GPU

    # 优化器和学习率调度器
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    start_time = time.time()
    myloss = LpLoss(size_average=False)  # L2损失函数

    # 记录训练和测试损失
    train_loss = np.zeros((epochs, 1))
    test_loss = np.zeros((epochs, 1))

    # 在训练循环部分修改
    accumulation_steps = 4  # 梯度累积步数
    batch_size = 1  # 保持小批次

    # 训练循环
    for ep in range(epochs):
        model.train()
        t1 = default_timer()
        train_mse = 0
        optimizer.zero_grad()  # 在epoch开始时清零梯度

        # 批次训练
        for i, (x, y) in enumerate(train_loader):
            x, y = x.cuda(), y.cuda()
            out = model(x)
            loss = F.mse_loss(out.view(batch_size, -1), y.view(batch_size, -1), reduction='mean')
            loss = loss / accumulation_steps
            loss.backward()
            
            train_mse += loss.item() * accumulation_steps * y.size(0)

            # 每accumulation_steps步更新一次权重
            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            train_mse += loss.item() * y.size(0)  # 累计MSE损失

             # 处理最后一个不完整的累积批次
        if len(train_loader) % accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()


        scheduler.step()  # 调整学习率
        model.eval()      # 设置为评估模式

        # 计算训练集L2损失
        train_L2 = 0
        with torch.no_grad():  # 禁用梯度计算
            for x, y in train_loader_L2:
                x, y = x.cuda(), y.cuda()
                out = model(x)
                l2 = myloss(out.view(ntrain, -1), y.view(ntrain, -1))
                train_L2 += l2.item()

        # 计算测试集L2损失
        test_L2 = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.cuda(), y.cuda()
                out = model(x)
                test_L2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

        # 计算平均损失
        train_mse /= len(train_loader)  # 平均MSE损失
        train_L2 /= ntrain              # 平均L2损失
        test_L2 /= ntest

        # 记录损失历史
        train_loss[ep,0] = train_L2
        test_loss[ep,0] = test_L2

        t2 = default_timer()

        # 输出训练信息
        print("Epoch: %d, time: %.3f, Train Loss: %.3e, Train l2: %.4f, Test l2: %.4f" %
              ( ep, t2-t1, train_mse, train_L2, test_L2))

    elapsed = time.time() - start_time
    print("\n=============================")
    print("Training done...")
    print('Training time: %.3f'%(elapsed))
    print("=============================\n")

    ################################################################
    # 保存设置
    ################################################################
    current_directory = os.getcwd()
    case = "Case_"
    folder_index = str(save_index)

    results_dir = "/" + case + folder_index +"/"
    save_results_to = current_directory + results_dir
    if not os.path.exists(save_results_to):
        os.makedirs(save_results_to)

    # 保存损失历史
    np.savetxt(save_results_to+'/train_loss.txt', train_loss)
    np.savetxt(save_results_to+'/test_loss.txt', test_loss)

    # 保存模型
    save_models_to = save_results_to +"model/"
    if not os.path.exists(save_models_to):
        os.makedirs(save_models_to)

    torch.save(model, save_models_to+'Darcy')

    ################################################################
    # 测试和可视化
    ################################################################
    dump_test =  save_results_to+'/Predictions/'
    os.makedirs(dump_test, exist_ok=True)

    # 创建单样本测试加载器用于详细测试和可视化
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                             batch_size=1, shuffle=False)
    pred = torch.zeros(ntest,s,s)  # 存储所有测试样本的预测结果
    index = 0
    test_l2 = 0
    t1 = default_timer()
    dataSegment = "Test"

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.cuda(), y.cuda()
            out = model(x)
            pred[index,:,:] = out  # 存储预测结果

            # 提取数据用于可视化
            perm_print = x[0,:,:,0].cpu().numpy()  # 边界系数（第一个通道）
            disp_pred = out.cpu().numpy()          # 预测解
            disp_true = y[0,:,:].cpu().numpy()     # 真实解

            # 绘制并保存对比图
            plotField(perm_print, disp_pred, disp_true, index, dump_test, dataSegment)

            # 计算当前样本的L2损失
            test_l2 += myloss(out.view(1, -1), y.view(1, -1)).item()
            index = index + 1

    test_l2 = test_l2/index  # 平均测试误差
    t2 = default_timer()
    testing_time = t2-t1

    # 保存测试结果到MAT文件
    scipy.io.savemat(save_results_to+'darcy_test.mat',
                     mdict={'x_test': x_test.numpy(),      # 测试输入
                            'y_test': y_test.numpy(),      # 真实解
                            'y_pred': pred.cpu().numpy(),  # 预测解
                            'testing_time': testing_time}) # 测试时间

    print("\n=============================")
    print('Testing error: %.3e'%(test_l2))
    print("=============================\n")

    # 绘制损失历史曲线
    num_epoch = epochs
    x = np.linspace(1, num_epoch, num_epoch)
    fig = plt.figure(constrained_layout=False, figsize=(7, 7))
    gs = fig.add_gridspec(1, 1)
    ax = fig.add_subplot(gs[0])
    ax.plot(x, train_loss[:,0], color='blue', label='Training Loss')
    ax.plot(x, test_loss[:,0], color='red', label='Testing Loss')
    ax.set_yscale('log')  # 对数坐标
    ax.set_ylabel('Loss')
    ax.set_xlabel('Epochs')
    ax.legend(loc='upper left')
    fig.savefig(save_results_to+'loss_his.png')

if __name__ == "__main__":
    save_index = 1  # 保存文件夹索引
    FNO_main(save_index)