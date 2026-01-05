import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import os
import datetime
import json
import joblib
import argparse
import numpy as np
import pkgutil
import importlib
import inspect
import datasets.generic_csv

# 强制重新加载，防止 IDE 缓存
importlib.reload(datasets.generic_csv)
print("🛠️ 当前加载的 Dataset 文件路径:", datasets.generic_csv.__file__)

# === 1. 导入工具模块 ===
from utils.scheduler import DDPMScheduler
from utils.visualizer import save_prediction_plot
from utils.metrics import MetricsCalculator
from utils.selector import select_csv_file

# === 2. 导入数据集类 ===
from datasets.generic_csv import GenericCSVDataset
try:
    from datasets.dataset import SineWaveDataset
except ImportError:
    SineWaveDataset = None

# === 3. 核心 MoE 包装器 ===
from network.moe import MoEDiffuser


# =======================================================
# 🔥 自动模型发现系统 (Auto-Discovery)
# =======================================================
def load_all_models_from_network():
    """自动扫描 network/ 文件夹，加载所有 Diffuser 结尾的模型类"""
    models = {}
    package_path = "network"

    for _, name, _ in pkgutil.iter_modules([package_path]):
        if name == "moe":
            continue  # 跳过 MoE 本身，它由 wrapper 处理

        module_name = f"{package_path}.{name}"
        try:
            module = importlib.import_module(module_name)
            for attr_name, obj in inspect.getmembers(module):
                if inspect.isclass(obj) and issubclass(obj, torch.nn.Module):
                    if "Diffuser" in attr_name and obj is not torch.nn.Module:
                        models[attr_name] = obj
        except Exception as e:
            print(f"⚠️ 无法加载模块 {name}: {e}")

    return models


MODEL_REGISTRY = load_all_models_from_network()
print(f"🤖 [Auto-Discovery] 系统已就绪，检测到模型: {list(MODEL_REGISTRY.keys())}")


# =======================================================
# ✅ 小工具：鲁棒实例化（兼容不同专家参数命名）
# =======================================================
def instantiate_model(ModelClass, seq_len: int, num_channels: int, device: torch.device):
    """
    尝试兼容不同专家构造函数参数命名:
      - seq_length / seq_len
      - input_channels / num_channels / in_channels
    """
    sig = inspect.signature(ModelClass.__init__)
    params = sig.parameters

    kwargs = {}

    # seq length
    if "seq_length" in params:
        kwargs["seq_length"] = int(seq_len)
    elif "seq_len" in params:
        kwargs["seq_len"] = int(seq_len)

    # channels
    if "input_channels" in params:
        kwargs["input_channels"] = int(num_channels)
    elif "num_channels" in params:
        kwargs["num_channels"] = int(num_channels)
    elif "in_channels" in params:
        kwargs["in_channels"] = int(num_channels)

    return ModelClass(**kwargs).to(device)


def _expert_smoke_test(expert: torch.nn.Module, C: int, L: int, device: torch.device):
    """MoE 组装时的最小可用性检测：forward(x,t,past) 可跑且输出 shape==输入"""
    expert.eval()
    with torch.no_grad():
        x = torch.randn(2, C, L, device=device)
        past = torch.randn(2, C, L, device=device)
        t = torch.randint(0, 1000, (2,), device=device).long()
        y = expert(x, t, past)

    if not isinstance(y, torch.Tensor):
        raise TypeError("expert output is not a Tensor")
    if y.shape != x.shape:
        raise ValueError(f"expert output shape {tuple(y.shape)} != expected {tuple(x.shape)}")
    expert.train()


# =======================================================
# ✅ Dataset Builder：复用 train_ds 的 scaler/feature_cols/target_cols/time_col
# =======================================================
def build_dataset(DatasetClass, seq_len, csv_path, mode, train_ds=None, **extra_kwargs):
    """
    目标：
    - train: 自动决定 feature_cols/target_cols/scaler
    - val/test: 复用 train 的 scaler/feature_cols/target_cols/time_col，保证一致
    - DatasetClass 不支持的参数自动忽略
    """
    sig = inspect.signature(DatasetClass.__init__)
    params = sig.parameters

    kwargs = {}

    if "seq_len" in params:
        kwargs["seq_len"] = int(seq_len)
    if "csv_file_path" in params:
        kwargs["csv_file_path"] = csv_path
    if "mode" in params:
        kwargs["mode"] = mode

    # 额外参数：channels_first/add_time_features/add_cyc_features/time_col...
    for k, v in extra_kwargs.items():
        if k in params:
            kwargs[k] = v

    # ✅ 复用 train_ds 的一致性字段
    if train_ds is not None:
        if "scaler" in params and hasattr(train_ds, "scaler"):
            kwargs["scaler"] = train_ds.scaler
        if "feature_cols" in params and hasattr(train_ds, "feature_cols"):
            kwargs["feature_cols"] = train_ds.feature_cols
        if "target_cols" in params and hasattr(train_ds, "target_cols"):
            kwargs["target_cols"] = train_ds.target_cols
        if "time_col" in params and hasattr(train_ds, "time_col") and train_ds.time_col is not None:
            kwargs["time_col"] = train_ds.time_col

    return DatasetClass(**kwargs)


# =======================================================
# 工厂：获取模型实例
# =======================================================
def get_model_instance(config, num_channels, device, target_indices=None):
    """智能工厂函数：支持 单模型 和 异构MoE"""
    model_name = config["model"]
    seq_len = int(config["seq_len"])

    if model_name == "MoEDiffuser":
        print(f"\n⚡ [MoE Assembly] 正在组装所有可用专家 (带兼容性检测)...")
        expert_instances = []

        for name, ModelClass in MODEL_REGISTRY.items():
            print(f"   -> 尝试添加专家组件: {name}")
            try:
                instance = instantiate_model(ModelClass, seq_len=seq_len, num_channels=num_channels, device=device)
                _expert_smoke_test(instance, C=num_channels, L=seq_len, device=device)
                expert_instances.append(instance)
                print(f"      ✅ 通过: {name}")
            except Exception as e:
                print(f"      ⚠️ 跳过: {name}（不兼容）: {e}")

        if len(expert_instances) == 0:
            raise RuntimeError("❌ 没有任何可用专家（全部不兼容），无法启动 MoE。")

        # ✅ 关键：把 target_indices 传给 MoEDiffuser，让 T=任务数（每个目标变量一个 gate）
        return MoEDiffuser(
            expert_instances=expert_instances,
            seq_length=seq_len,
            num_channels=num_channels,
            device=device,
            target_indices=target_indices,
        ).to(device)

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"❌ 未知模型: {model_name}")

    ModelClass = MODEL_REGISTRY[model_name]
    return instantiate_model(ModelClass, seq_len=seq_len, num_channels=num_channels, device=device)


# =======================================================
# ✅ 评估相关：shape 工具函数（关键修复：不再 squeeze）
# =======================================================
def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _bcl_to_lc(x_bcl):
    """x_bcl: [B,C,L] -> [L,C]（取 B=0）"""
    x_bcl = _to_numpy(x_bcl)
    if x_bcl.ndim != 3:
        raise RuntimeError(f"_bcl_to_lc expects [B,C,L], got {x_bcl.shape}")
    return x_bcl[0].transpose(1, 0)  # [L,C]


# =======================================================
# main
# =======================================================
def main():
    config = {
        "seq_len": 50,
        "batch_size": 32,
        "epochs": 50,
        "phase1_epochs": 20,
        "phase2_epochs": 30,
        "lr": 1e-3,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "csv_path": None,
        "model": None,
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--csv_path", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            config.update(json.load(f))
    if args.csv_path:
        config["csv_path"] = args.csv_path
    if args.model:
        config["model"] = args.model

    DEVICE = torch.device(config["device"])
    SEQ_LEN = int(config["seq_len"])
    BATCH_SIZE = int(config["batch_size"])

    # =======================================================
    # 2. 交互式选择
    # =======================================================
    DatasetClass = GenericCSVDataset

    if config["csv_path"] is None:
        print("\n👇 [交互模式] 请选择数据来源:")
        print(" [1] 读取 CSV 文件 (GenericCSVDataset)")
        if SineWaveDataset:
            print(" [2] 生成正弦波模拟数据 (SineWaveDataset - 调试用)")

        data_choice = input("👉 请输入序号: ").strip()

        if data_choice == "1":
            print("   (正在打开文件选择器...)")
            csv_path = select_csv_file("csv_data")
            if not csv_path:
                print("❌ 未选择文件，程序退出。")
                return
            config["csv_path"] = csv_path
            DatasetClass = GenericCSVDataset

        elif data_choice == "2" and SineWaveDataset:
            print("✅ 已选择: 正弦波模拟数据")
            config["csv_path"] = "SineWave_Sim"
            DatasetClass = SineWaveDataset

        else:
            print("⚠️ 无效选择，默认使用 CSV")
            config["csv_path"] = select_csv_file("csv_data")
            DatasetClass = GenericCSVDataset
    else:
        if config["csv_path"] == "SineWave_Sim" and SineWaveDataset:
            DatasetClass = SineWaveDataset

    # B. 选择模型架构
    if config["model"] is None:
        print("\n👇 [交互模式] 请选择模型架构:")
        model_names = list(MODEL_REGISTRY.keys())

        for i, name in enumerate(model_names):
            print(f" [{i+1}] {name}")

        moe_idx = len(model_names) + 1
        print(f" [{moe_idx}] MoEDiffuser (全专家集成 + MILE竞择)")

        try:
            choice = int(input("👉 请输入序号: ").strip())
            if choice == moe_idx:
                config["model"] = "MoEDiffuser"
            elif 1 <= choice <= len(model_names):
                config["model"] = model_names[choice - 1]
            else:
                print("⚠️ 无效选择，默认使用第一个模型")
                config["model"] = model_names[0]
        except Exception:
            config["model"] = model_names[0]

    print(f"\n✅ 任务锁定: 数据=[{os.path.basename(config['csv_path'])}] | 模型=[{config['model']}]")

    # =======================================================
    # 3. 实验目录
    # =======================================================
    dataset_name = os.path.basename(config["csv_path"]).split(".")[0]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{config['model']}_{dataset_name}_{timestamp}"
    experiment_dir = os.path.join("results", run_name)
    os.makedirs(experiment_dir, exist_ok=True)

    with open(os.path.join(experiment_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # =======================================================
    # 4. 数据加载（val/test 复用 train 的 scaler/feature_cols/target_cols/time_col）
    # =======================================================
    print("\n>>> Loading Data...")
    full_train_ds = build_dataset(
        DatasetClass,
        seq_len=SEQ_LEN,
        csv_path=config["csv_path"],
        mode="train",
        channels_first=True,
        add_time_features=True,
        add_cyc_features=True,
    )
    val_ds = build_dataset(
        DatasetClass,
        seq_len=SEQ_LEN,
        csv_path=config["csv_path"],
        mode="val",
        train_ds=full_train_ds,
        channels_first=True,
        add_time_features=True,
        add_cyc_features=True,
    )

    NUM_CHANNELS = full_train_ds.num_channels
    print(f"✅ 训练集变量数: {NUM_CHANNELS} (Shape: {full_train_ds[0][0].shape})")

    if val_ds.num_channels != NUM_CHANNELS:
        print(f"❌ 严重错误: 验证集变量数 ({val_ds.num_channels}) 与训练集 ({NUM_CHANNELS}) 不一致！")
        raise ValueError("Channel Mismatch detected!")

    print(f"✅ 验证集变量数: {val_ds.num_channels} (检查通过)")

    # 保存 scaler/cols
    if hasattr(full_train_ds, "scaler"):
        joblib.dump(full_train_ds.scaler, os.path.join(experiment_dir, "scaler.pkl"))
    if hasattr(full_train_ds, "feature_cols"):
        with open(os.path.join(experiment_dir, "feature_cols.json"), "w") as f:
            json.dump(full_train_ds.feature_cols, f, indent=2, ensure_ascii=False)
    if hasattr(full_train_ds, "target_cols"):
        with open(os.path.join(experiment_dir, "target_cols.json"), "w") as f:
            json.dump(full_train_ds.target_cols, f, indent=2, ensure_ascii=False)

    # =======================================================
    # 5. 初始化模型 / 优化器 / 调度器
    # =======================================================
    target_indices = getattr(full_train_ds, "target_indices", None)
    model = get_model_instance(config, NUM_CHANNELS, DEVICE, target_indices=target_indices)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = DDPMScheduler(num_timesteps=1000, device=DEVICE)

    # =======================================================
    # 6. 智能分流训练
    # =======================================================
    if config["model"] == "MoEDiffuser":
        print("\n🚀 [Mode: MoE Stacking] 启动双阶段训练策略 (含 Log 回显)...")
        train_moe_stacking(model, full_train_ds, val_ds, optimizer, scheduler, config, experiment_dir, DEVICE)
    else:
        print(f"\n🚀 [Mode: Standard] 启动标准训练流程 ({config['model']})...")
        train_standard(model, full_train_ds, val_ds, optimizer, scheduler, config, experiment_dir, DEVICE)

    print(f"\n🎉 训练结束! 结果已保存: {experiment_dir}")


# =======================================================
# 训练逻辑封装
# =======================================================
def log_moe_status(model, past_batch, epoch, prefix=""):
    """实时打印专家权重（现在是按 task 打印）"""
    model.eval()
    with torch.no_grad():
        if past_batch.dim() != 3:
            raise RuntimeError(f"log_moe_status expects [B,C,L], got {past_batch.shape}")

        # weights: [B,T,E]
        _, weights = model(None, None, past_batch, return_weights=True)
        avg_w = weights.mean(dim=(0, 1)).cpu().numpy()  # [E]

    names = model.expert_names
    info = " | ".join([f"{n[:5]}:{w:.3f}" for n, w in zip(names, avg_w)])
    print(f"   📊 [{prefix} Ep{epoch}] Task-Avg Gate: {info}")
    model.train()


def train_standard(model, train_ds, val_ds, optimizer, scheduler, config, save_dir, device):
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    model.train()

    target_idx = getattr(train_ds, "target_indices", None)
    if not target_idx:
        target_idx = list(range(getattr(train_ds, "num_channels", 1)))

    for epoch in range(config["epochs"]):
        epoch_loss = 0.0
        for past, future in train_loader:
            past, future = past.to(device), future.to(device)

            t = torch.randint(0, 1000, (past.shape[0],), device=device).long()
            noise = torch.randn_like(future)
            noisy_future = scheduler.add_noise(future, noise, t)

            pred_noise = model(noisy_future, t, past)

            # ✅ 关键：loss 只在 target 通道上算（每任务=一个目标变量）
            loss = F.mse_loss(pred_noise[:, target_idx, :], noise[:, target_idx, :])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1}/{config['epochs']} | Loss: {avg_loss:.6f}")

        if (epoch + 1) % 5 == 0:
            run_evaluation(model, scheduler, val_ds, f"Ep{epoch+1}", device, save_dir)

    torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))


def train_moe_stacking(model, full_train_ds, val_ds, optimizer, scheduler, config, save_dir, device):
    len_expert = int(len(full_train_ds) * 0.8)
    len_gate = len(full_train_ds) - len_expert
    expert_ds, gate_ds = random_split(full_train_ds, [len_expert, len_gate])

    expert_loader = DataLoader(expert_ds, batch_size=config["batch_size"], shuffle=True)
    gate_loader = DataLoader(gate_ds, batch_size=config["batch_size"], shuffle=True)

    print(f"📊 MoE 数据拆分: Expert训练集={len(expert_ds)} | 门控微调集={len(gate_ds)}")

    target_idx = getattr(full_train_ds, "target_indices", None)
    if not target_idx:
        target_idx = list(range(getattr(full_train_ds, "num_channels", 1)))

    # --- Phase 1 ---
    print(f"\n👉 [Phase 1] 专家混战 (所有模型共同训练)...")
    model.train()
    for epoch in range(config["phase1_epochs"]):
        epoch_loss = 0.0
        last_batch = None

        for past, future in expert_loader:
            past, future = past.to(device), future.to(device)
            last_batch = past

            t = torch.randint(0, 1000, (past.shape[0],), device=device).long()
            noise = torch.randn_like(future)
            noisy_future = scheduler.add_noise(future, noise, t)

            pred_noise = model(noisy_future, t, past)

            # ✅ 关键：只在 target 通道上算 loss
            loss = F.mse_loss(pred_noise[:, target_idx, :], noise[:, target_idx, :])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"   [P1] Epoch {epoch+1} | Loss: {epoch_loss/max(1,len(expert_loader)):.6f}")

        if (epoch + 1) % 5 == 0 and last_batch is not None:
            log_moe_status(model, last_batch, epoch + 1, "P1")

    # --- Phase 2 ---
    print(f"\n👉 [Phase 2] 冻结专家，MILE 竞择学习...")
    model.freeze_experts()
    gate_optim = torch.optim.Adam(model.mmoe_gating.parameters(), lr=1e-4)

    best_loss = float("inf")
    patience = 0

    for epoch in range(config["phase2_epochs"]):
        model.train()
        gate_loss = 0.0
        last_batch = None

        for past, future in gate_loader:
            past, future = past.to(device), future.to(device)
            last_batch = past

            t = torch.randint(0, 1000, (past.shape[0],), device=device).long()
            noise = torch.randn_like(future)
            noisy_future = scheduler.add_noise(future, noise, t)

            pred_noise = model(noisy_future, t, past)

            # ✅ 关键：只在 target 通道上算 loss
            loss = F.mse_loss(pred_noise[:, target_idx, :], noise[:, target_idx, :])

            gate_optim.zero_grad()
            loss.backward()
            gate_optim.step()

            gate_loss += loss.item()

        avg_loss = gate_loss / max(1, len(gate_loader))
        print(f"   [P2] Epoch {epoch+1} | Gate Loss: {avg_loss:.6f}")

        if last_batch is not None:
            log_moe_status(model, last_batch, epoch + 1, "P2")

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))
        else:
            patience += 1
            if patience >= 5:
                print("🛑 门控微调已收敛。")
                break

    run_evaluation(model, scheduler, val_ds, "Final", device, save_dir)
    export_moe_logs(model, val_ds, device, save_dir)


def run_evaluation(model, scheduler, dataset, epoch_name, device, save_dir):
    """
    ✅ 修复点：
    - 不 squeeze
    - 统一 [B,C,L] -> [L,C] 再 inverse_transform
    - 指标/画图只针对 dataset.target_cols（非时间特征）
    """
    model.eval()
    indices = np.random.choice(len(dataset), min(5, len(dataset)), replace=False)

    target_idx = getattr(dataset, "target_indices", None)
    if not target_idx:
        target_idx = list(range(getattr(dataset, "num_channels", 1)))

    preds_list, trues_list = [], []
    print(f"   🔍 Evaluating ({epoch_name})...")

    for i, idx in enumerate(indices):
        past, true_future = dataset[idx]                  # [C,L]
        past_bcl = past.unsqueeze(0).to(device)           # [1,C,L]
        true_bcl = true_future.unsqueeze(0).to(device)    # [1,C,L]

        with torch.no_grad():
            gen_bcl = scheduler.sample(model, past_bcl, dataset.seq_len)  # [1,C,L]

        past_lc = _bcl_to_lc(past_bcl)   # [L,C]
        true_lc = _bcl_to_lc(true_bcl)   # [L,C]
        pred_lc = _bcl_to_lc(gen_bcl)    # [L,C]

        if hasattr(dataset, "inverse_transform"):
            past_raw = dataset.inverse_transform(past_lc)  # [L,C]
            true_raw = dataset.inverse_transform(true_lc)  # [L,C]
            pred_raw = dataset.inverse_transform(pred_lc)  # [L,C]
        else:
            past_raw, true_raw, pred_raw = past_lc, true_lc, pred_lc

        # ✅ 指标：只算 target_cols 对应通道
        true_t = np.asarray(true_raw)[:, target_idx]
        pred_t = np.asarray(pred_raw)[:, target_idx]
        trues_list.extend(true_t.reshape(-1).tolist())
        preds_list.extend(pred_t.reshape(-1).tolist())

        # ✅ 画图：只画 target_cols；max_channels=None 表示全画（由 visualizer 自动决定）
        if i == 0:
            save_prediction_plot(
                past_raw, true_raw, pred_raw,
                epoch_name, save_dir,
                dataset=dataset,
                sample_idx=idx,
                use_target_only=True,
                max_channels=None,
            )

    metrics = MetricsCalculator.compute(trues_list, preds_list)
    print(f"      -> RMSE: {metrics['RMSE']:.4f} | R2: {metrics['R2']:.4f}")
    model.train()


def export_moe_logs(model, dataset, device, save_dir):
    print("📝 导出 MoE 门控权重日志...")
    model.load_state_dict(torch.load(os.path.join(save_dir, "model_weights.pth"), map_location=device))
    model.eval()

    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    logs = []

    with torch.no_grad():
        for past, _ in loader:
            past = past.to(device)
            _, weights = model(None, None, past, return_weights=True)  # [B,T,E]
            logs.append(weights.cpu().numpy())

    final = np.concatenate(logs, axis=0)
    np.save(os.path.join(save_dir, "gate_weights_log.npy"), final)
    print(f"✅ 日志已保存: gate_weights_log.npy")


if __name__ == "__main__":
    main()
