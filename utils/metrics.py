import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class MetricsCalculator:
    @staticmethod
    def compute(y_true, y_pred):
        """
        输入:
            y_true: 真实值 (numpy array 或 list), 形状可以是 (N, 1) 或 (N,)
            y_pred: 预测值 (numpy array 或 list)
        输出:
            字典: {'MAE': float, 'RMSE': float, 'MAPE': float, 'R2': float}
        """
        # 1. 确保输入是 numpy 数组并展平
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        # 2. 计算基础指标
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # 3. 计算 MAPE (Mean Absolute Percentage Error)
        # ⚠️ 注意: 如果真实值有 0，MAPE 会爆炸。这里加个极小值 epsilon 防止除零
        epsilon = 1e-10 
        # 逻辑: abs((真 - 假) / 真) * 100%
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
        
        return {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,  # 结果是百分比，例如 2.5 代表 2.5%
            "R2": r2       # 越接近 1 越好，负数代表模型比瞎猜还烂
        }