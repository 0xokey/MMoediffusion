import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 建议改名为 SineWaveDataset 以匹配 train.py 的逻辑
class SineWaveDataset(Dataset):
    def __init__(self, seq_len=50, data_size=1000, csv_file_path=None, mode='train'):
        """
        初始化数据集
        :param seq_len: 时间序列长度
        :param data_size: 样本数量
        :param csv_file_path: 占位参数，为了兼容 train.py 的通用调用接口
        :param mode: 'train' 或 'test'
        """
        self.seq_len = seq_len
        self.mode = mode
        
        # ✅ [新增] 必须定义通道数，train.py 需要用它来初始化模型
        self.num_channels = 1 
        
        # [演示用] 生成模拟的正弦波数据 (带一些随机性)
        # 模拟真实的非标准数据: 均值=50, 振幅=20
        # data_size 个样本，每个样本总长 = seq_len * 2 (Input + Label)
        x = np.linspace(0, 100, data_size * seq_len * 2).reshape(data_size, -1)
        raw_data = 50 + 20 * np.sin(x) + np.random.normal(0, 2, x.shape)
        
        # 切分特征(历史)和标签(未来)
        self.past = raw_data[:, :seq_len]
        self.future = raw_data[:, seq_len:seq_len*2]
        
        # --- 核心：数据标准化 ---
        self.scaler = StandardScaler()
        # 拼接在一起 fit，保证尺度一致
        full_data = np.concatenate([self.past, self.future], axis=1)
        self.scaler.fit(full_data.reshape(-1, 1)) # 全局 Fit
        
        # Transform
        self.past_scaled = self.scaler.transform(self.past.reshape(-1, 1)).reshape(data_size, seq_len)
        self.future_scaled = self.scaler.transform(self.future.reshape(-1, 1)).reshape(data_size, seq_len)

        # 转 Tensor
        # 注意维度：[Batch, Seq_Len] -> 后续在 __getitem__ 转为 [Channel, Seq_Len]
        self.past_tensor = torch.FloatTensor(self.past_scaled)
        self.future_tensor = torch.FloatTensor(self.future_scaled)

    def __len__(self):
        return len(self.past_tensor)

    def __getitem__(self, idx):
        # 返回: (历史条件, 真实未来)
        # 维度变换: [Seq_Len] -> [1, Seq_Len] (即 [Channel, Seq])
        past = self.past_tensor[idx].unsqueeze(0)   
        future = self.future_tensor[idx].unsqueeze(0)
        return past, future

    def inverse_transform(self, scaled_data):
        """工具函数：把预测结果还原回原始量纲"""
        # 兼容 Tensor 和 Numpy
        if isinstance(scaled_data, torch.Tensor):
            scaled_data = scaled_data.cpu().detach().numpy()
            
        # 兼容维度: [Channel, Seq] 或 [Batch, Channel, Seq]
        # 如果是 [Channel, Seq] 且 Channel=1，直接 flatten 即可
        # 如果是多变量，这里需要更复杂的处理，但在 SineWaveDataset 里我们知道是单变量
        
        original_shape = scaled_data.shape
        flat_data = scaled_data.flatten().reshape(-1, 1)
        
        raw_data = self.scaler.inverse_transform(flat_data)
        
        return raw_data.reshape(original_shape)