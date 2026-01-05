import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class GenericCSVDataset(Dataset):
    """
    Time-series dataset for forecasting (multivariate):

    - Auto-detect / parse time column (date/time/timestamp)
    - Optional time feature engineering (+ cyclical sin/cos)
    - feature_cols: model input channels (base numeric + time engineered)
    - target_cols: what you REALLY want to predict/plot/metric (default: base numeric only)
    - train/val/test can reuse scaler/feature_cols/target_cols from train to keep consistency
    - Return shape: [C,L] if channels_first=True else [L,C]
    """

    # 你时间工程里会出现的列名（默认目标里会排除它们）
    _TIME_ENGINEERED_SET = {
        "hour", "minute", "dayofweek", "day", "month", "dayofyear",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    }

    def __init__(
        self,
        seq_len: int,
        csv_file_path: str | None = None,
        mode: str = "train",
        channels_first: bool = True,
        time_col: str | None = None,
        add_time_features: bool = True,
        add_cyc_features: bool = True,
        feature_cols: list[str] | None = None,
        target_cols: list[str] | None = None,
        scaler: MinMaxScaler | None = None,
        sort_by_time: bool = True,
    ):
        self.seq_len = int(seq_len)
        self.mode = mode
        self.channels_first = channels_first

        # 供 train/visualizer 使用的元信息
        self.time_col: str | None = None
        self.time_values_all = None   # 全量时间轴（np array: datetime64 或 index）
        self.time_slice = None        # 当前 split 的时间轴

        self.feature_cols: list[str] = []
        self.target_cols: list[str] = []
        self.target_indices: list[int] = []

        # =========================
        # A) 兜底：无文件 -> 随机数据
        # =========================
        if csv_file_path is None:
            raw = np.random.rand(2000, 7).astype(np.float32)
            df = pd.DataFrame(raw, columns=[f"f{i}" for i in range(raw.shape[1])])
            self.time_values_all = np.arange(len(df))  # 用 index 当作时间轴

            df_num = df.copy()
            base_numeric_cols = list(df_num.columns)

            self.feature_cols = base_numeric_cols
            self.target_cols = base_numeric_cols if target_cols is None else list(target_cols)

        # =========================
        # B) 读取 CSV
        # =========================
        else:
            df = pd.read_csv(csv_file_path, dtype=str)

            # 0) drop Unnamed 列
            drop_unnamed = [c for c in df.columns if c.strip().lower().startswith("unnamed")]
            if drop_unnamed:
                df = df.drop(columns=drop_unnamed)

            # 1) 自动探测时间列
            if time_col is None:
                cand = [
                    c for c in df.columns
                    if ("date" in c.lower() or "time" in c.lower() or "timestamp" in c.lower())
                ]
                time_col = cand[0] if cand else None

            engineered_time_cols: list[str] = []

            # 2) 解析时间列 + 排序 + 保存时间轴
            if time_col is not None and time_col in df.columns:
                dt = pd.to_datetime(df[time_col], errors="coerce")  # ✅ remove infer_datetime_format

                if dt.notna().any():
                    self.time_col = time_col
                    df[time_col] = dt
                    df = df.dropna(subset=[time_col])

                    if sort_by_time:
                        df = df.sort_values(time_col).reset_index(drop=True)

                    self.time_values_all = df[time_col].to_numpy()
                else:
                    # 时间列解析全失败 -> 退化为 index 时间轴
                    self.time_col = None
                    self.time_values_all = np.arange(len(df))
            else:
                self.time_col = None
                self.time_values_all = np.arange(len(df))

            # 3) 识别“原始数值列”（默认 target 的来源）
            #    规则：除 time_col 外，能 to_numeric 成功一部分数据的列视为 base_numeric
            candidate_cols = [c for c in df.columns if c != self.time_col]
            tmp_num = df[candidate_cols].apply(pd.to_numeric, errors="coerce")

            base_numeric_cols = [c for c in candidate_cols if tmp_num[c].notna().any()]
            # ✅ 典型：ETTh1 -> ['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']

            # 4) 时间特征工程（只有当 time_col 是真实 datetime 时才做）
            if add_time_features and self.time_col is not None:
                dt = df[self.time_col].dt

                df["hour"] = dt.hour.astype(np.float32)
                df["minute"] = dt.minute.astype(np.float32)
                df["dayofweek"] = dt.dayofweek.astype(np.float32)
                df["day"] = dt.day.astype(np.float32)
                df["month"] = dt.month.astype(np.float32)
                df["dayofyear"] = dt.dayofyear.astype(np.float32)

                engineered_time_cols += ["hour", "minute", "dayofweek", "day", "month", "dayofyear"]

                if add_cyc_features:
                    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).astype(np.float32)
                    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).astype(np.float32)

                    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0).astype(np.float32)
                    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0).astype(np.float32)

                    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0).astype(np.float32)
                    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0).astype(np.float32)

                    engineered_time_cols += ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]

            # 5) feature_cols（模型输入）
            if feature_cols is None:
                # 默认：base_numeric + engineered_time_cols（让模型能用时间特征）
                auto_cols = list(base_numeric_cols)
                for c in engineered_time_cols:
                    if c in df.columns:
                        auto_cols.append(c)

                # 如果 base_numeric_cols 为空，退化为“所有非 time_col 列”
                if len(auto_cols) == 0:
                    auto_cols = [c for c in df.columns if c != self.time_col]

                self.feature_cols = auto_cols
            else:
                # val/test 复用 train 的 feature_cols；缺列补 0
                self.feature_cols = list(feature_cols)
                for c in self.feature_cols:
                    if c not in df.columns:
                        df[c] = 0.0

            # 6) target_cols（预测/评估/画图）
            if target_cols is None:
                # ✅ 默认只预测“原始数值列”
                if len(base_numeric_cols) > 0:
                    self.target_cols = list(base_numeric_cols)
                else:
                    # 退化：feature_cols 里排除时间工程列
                    drop_set = set(engineered_time_cols)
                    self.target_cols = [c for c in self.feature_cols if c not in drop_set]
            else:
                self.target_cols = list(target_cols)

            # 7) 数值化 df_num：仅保留 feature_cols
            df_num = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
            df_num = df_num.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

        # =========================
        # C) 数组化 / channels
        # =========================
        self.raw_data = df_num.values.astype(np.float32)
        self.num_channels = int(self.raw_data.shape[1])

        # ✅ target_indices（在 feature_cols 中的位置）
        self.target_indices = [self.feature_cols.index(c) for c in self.target_cols if c in self.feature_cols]
        if len(self.target_indices) == 0:
            # 兜底：至少不为空
            self.target_indices = list(range(self.num_channels))
            self.target_cols = [self.feature_cols[i] for i in self.target_indices]

        # =========================
        # D) train/val/test split（同时切 time_slice）
        # =========================
        total_len = len(self.raw_data)
        train_end = int(total_len * 0.8)
        val_end = int(total_len * 0.9)

        if mode == "train":
            data_slice = self.raw_data[:train_end]
            self.time_slice = self.time_values_all[:train_end] if self.time_values_all is not None else None
        elif mode == "val":
            data_slice = self.raw_data[train_end:val_end]
            self.time_slice = self.time_values_all[train_end:val_end] if self.time_values_all is not None else None
        elif mode == "test":
            data_slice = self.raw_data[val_end:]
            self.time_slice = self.time_values_all[val_end:] if self.time_values_all is not None else None
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # =========================
        # E) scaler：val/test 复用 train 的 scaler
        # =========================
        if scaler is None:
            self.scaler = MinMaxScaler()
            self.scaler.fit(self.raw_data[:train_end])
        else:
            self.scaler = scaler

        normalized = self.scaler.transform(data_slice).astype(np.float32)
        self.data_tensor = torch.from_numpy(normalized)

        # 打印信息（只在 train 打）
        if mode == "train":
            print(f"✅ [Dataset] time_col={'None' if self.time_col is None else self.time_col} | channels={self.num_channels}")
            print(f"✅ [Dataset] feature_cols example: {self.feature_cols[:8]} ...")
            print(f"✅ [Dataset] target_cols: {self.target_cols[:8]} ...")

    def __len__(self):
        return max(0, len(self.data_tensor) - 2 * self.seq_len)

    def __getitem__(self, idx):
        idx = int(idx)
        s = idx
        m = idx + self.seq_len
        e = idx + 2 * self.seq_len

        past = self.data_tensor[s:m, :]     # [L, C]
        future = self.data_tensor[m:e, :]   # [L, C]

        if self.channels_first:
            return past.T.contiguous(), future.T.contiguous()  # [C, L]
        return past.contiguous(), future.contiguous()          # [L, C]

    def get_time_window(self, idx):
        """
        给画图用：返回该样本 past/future 对应的时间轴
        - past_t: len=seq_len
        - future_t: len=seq_len
        """
        s = int(idx)
        m = s + self.seq_len
        e = s + 2 * self.seq_len

        if self.time_slice is None:
            return np.arange(s, m), np.arange(m, e)

        return self.time_slice[s:m], self.time_slice[m:e]

    def inverse_transform(self, data):
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        data = np.asarray(data)

        if data.ndim == 2:
            if data.shape[1] == self.num_channels:  # [L,C]
                return self.scaler.inverse_transform(data)
            if data.shape[0] == self.num_channels:  # [C,L]
                return self.scaler.inverse_transform(data.T)

        if data.ndim == 3:
            x = data[0]
            if x.shape[-1] == self.num_channels:    # [L,C]
                return self.scaler.inverse_transform(x)
            if x.shape[0] == self.num_channels:     # [C,L]
                return self.scaler.inverse_transform(x.T)

        # fallback
        try:
            flat = data.reshape(-1, self.num_channels)
            return self.scaler.inverse_transform(flat)
        except Exception:
            return data
