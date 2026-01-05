import os
import json
import joblib
import inspect
import importlib
import pkgutil
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

from utils.scheduler import DDPMScheduler
from datasets.generic_csv import GenericCSVDataset
from network.moe import MoEDiffuser  # MoE wrapper


# =========================================================
# 0) 小工具：shape 统一
# =========================================================
def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _ensure_lc_from_cl(x_cl, name="x"):
    """
    你的 Dataset 输出是 [C,L] (channels_first=True)，这里统一转成 [L,C]
    也兼容 [L,C]
    """
    x = _to_numpy(x_cl)
    if x.ndim == 1:
        return x.reshape(-1, 1)

    if x.ndim != 2:
        raise RuntimeError(f"{name} expects 2D, got {x.shape}")

    # 如果是 [C,L]，转成 [L,C]
    # 经验判断：C 通常远小于 L
    if x.shape[0] <= 64 and x.shape[1] > x.shape[0]:
        return x.T
    return x


def _bcl_to_lc(x_bcl, name="x_bcl"):
    """
    [B,C,L] -> [L,C] pick B=0
    """
    x = _to_numpy(x_bcl)
    if x.ndim != 3:
        raise RuntimeError(f"{name} expects [B,C,L], got {x.shape}")
    return x[0].transpose(1, 0)


def _infer_target_indices(feature_cols, target_cols):
    if not feature_cols or not target_cols:
        return None
    idx = []
    f2i = {c: i for i, c in enumerate(feature_cols)}
    for tc in target_cols:
        if tc in f2i:
            idx.append(int(f2i[tc]))
    return idx if len(idx) > 0 else None


# =========================================================
# 1) 自动发现：和 train.py 同一套逻辑
# =========================================================
def load_all_models_from_network():
    models = {}
    package_path = "network"

    for _, name, _ in pkgutil.iter_modules([package_path]):
        if name == "moe":
            continue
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
print(f"🤖 [Predict] Auto-Discovery 检测到模型: {list(MODEL_REGISTRY.keys())}")


def instantiate_model(ModelClass, seq_len: int, num_channels: int, device: torch.device):
    """兼容不同专家构造函数参数命名"""
    sig = inspect.signature(ModelClass.__init__)
    params = sig.parameters

    kwargs = {}

    if "seq_length" in params:
        kwargs["seq_length"] = int(seq_len)
    elif "seq_len" in params:
        kwargs["seq_len"] = int(seq_len)

    if "input_channels" in params:
        kwargs["input_channels"] = int(num_channels)
    elif "num_channels" in params:
        kwargs["num_channels"] = int(num_channels)
    elif "in_channels" in params:
        kwargs["in_channels"] = int(num_channels)

    return ModelClass(**kwargs).to(device)


def build_dataset_with_train_assets(
    seq_len,
    csv_path,
    mode,
    scaler=None,
    feature_cols=None,
    target_cols=None,
    time_col=None,
    channels_first=True,
    add_time_features=True,
    add_cyc_features=True,
):
    """
    尽量复现 train.py 的 Dataset 构建方式，确保通道一致
    """
    sig = inspect.signature(GenericCSVDataset.__init__)
    params = sig.parameters

    kwargs = {
        "seq_len": int(seq_len),
        "csv_file_path": csv_path,
        "mode": mode,
    }

    # 和 train.py 对齐的 extra kwargs
    if "channels_first" in params:
        kwargs["channels_first"] = bool(channels_first)
    if "add_time_features" in params:
        kwargs["add_time_features"] = bool(add_time_features)
    if "add_cyc_features" in params:
        kwargs["add_cyc_features"] = bool(add_cyc_features)
    if time_col is not None and "time_col" in params:
        kwargs["time_col"] = time_col

    # 训练资产复用
    if scaler is not None and "scaler" in params:
        kwargs["scaler"] = scaler
    if feature_cols is not None and "feature_cols" in params:
        kwargs["feature_cols"] = feature_cols
    if target_cols is not None and "target_cols" in params:
        kwargs["target_cols"] = target_cols

    ds = GenericCSVDataset(**kwargs)

    # 兜底提示
    if scaler is not None and "scaler" not in params:
        print("⚠️ [Predict] 你的 GenericCSVDataset 不支持 __init__ 传入 scaler，"
              "可能导致 normalized_data 不会按训练 scaler 重算。")
        print("   ✅ 建议：给 GenericCSVDataset 加 __init__(..., scaler=None, feature_cols=None, target_cols=None)，"
              "若 scaler 传入则跳过 fit，直接 transform。")

    return ds


# =========================================================
# 2) 评估指标：只对 target 通道
# =========================================================
def compute_metrics(true_lc: np.ndarray, pred_lc: np.ndarray, target_idx=None):
    """
    true_lc/pred_lc: (L, C)
    target_idx: list[int] or None -> None means all channels
    """
    true_lc = np.asarray(true_lc)
    pred_lc = np.asarray(pred_lc)

    if true_lc.ndim == 1:
        true_lc = true_lc.reshape(-1, 1)
    if pred_lc.ndim == 1:
        pred_lc = pred_lc.reshape(-1, 1)

    if target_idx is not None and len(target_idx) > 0:
        true_eval = true_lc[:, target_idx]
        pred_eval = pred_lc[:, target_idx]
    else:
        true_eval = true_lc
        pred_eval = pred_lc

    mae = mean_absolute_error(true_eval.reshape(-1), pred_eval.reshape(-1))
    rmse = np.sqrt(mean_squared_error(true_eval.reshape(-1), pred_eval.reshape(-1)))

    # per-channel（针对 eval 的通道集合）
    C = true_eval.shape[1]
    per_mae, per_rmse = [], []
    for c in range(C):
        per_mae.append(mean_absolute_error(true_eval[:, c], pred_eval[:, c]))
        per_rmse.append(np.sqrt(mean_squared_error(true_eval[:, c], pred_eval[:, c])))

    return mae, rmse, per_mae, per_rmse


# =========================================================
# 3) 主推理函数
# =========================================================
def predict(experiment_folder):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------- 1) config --------
    config_path = os.path.join(experiment_folder, "config.json")
    if not os.path.exists(config_path):
        print(f"❌ 找不到配置文件: {config_path}")
        return
    with open(config_path, "r") as f:
        config = json.load(f)

    seq_len = int(config["seq_len"])
    model_name = config["model"]
    csv_path = config.get("csv_path", None)

    print(f"📂 已加载实验配置: {experiment_folder}")
    print(f"   Model={model_name} | seq_len={seq_len}")

    # -------- 2) scaler / feature_cols / target_cols --------
    scaler_path = os.path.join(experiment_folder, "scaler.pkl")
    if not os.path.exists(scaler_path):
        print("❌ 找不到 scaler.pkl，无法还原数据尺度。")
        return
    scaler = joblib.load(scaler_path)

    feature_cols = None
    feature_cols_path = os.path.join(experiment_folder, "feature_cols.json")
    if os.path.exists(feature_cols_path):
        with open(feature_cols_path, "r") as f:
            feature_cols = json.load(f)

    target_cols = None
    target_cols_path = os.path.join(experiment_folder, "target_cols.json")
    if os.path.exists(target_cols_path):
        with open(target_cols_path, "r") as f:
            target_cols = json.load(f)

    # 推断 target_indices（任务集合）
    inferred_target_indices = _infer_target_indices(feature_cols, target_cols)
    if inferred_target_indices is not None:
        print(f"🎯 [Predict] inferred target_indices={inferred_target_indices} (from target_cols.json)")
    else:
        print("⚠️ [Predict] 未能从 target_cols.json 推断 target_indices，将尝试从 dataset.target_indices 获取。")

    # -------- 3) 构建 test dataset 获取 num_channels/target_indices --------
    if not csv_path or not os.path.exists(csv_path):
        print(f"⚠️ config.csv_path 不存在或已移动: {csv_path}")
        print("   你仍可用模式 [2] 手动指定新 CSV 推理。")

    test_dataset = None
    if csv_path and os.path.exists(csv_path):
        test_dataset = build_dataset_with_train_assets(
            seq_len=seq_len,
            csv_path=csv_path,
            mode="test",
            scaler=scaler,
            feature_cols=feature_cols,
            target_cols=target_cols,
            time_col=getattr(config, "time_col", None) if isinstance(config, dict) else None,
            channels_first=True,
            add_time_features=True,
            add_cyc_features=True,
        )
        if len(test_dataset) == 0:
            print("⚠️ 测试集样本不足（len=0）")
            test_dataset = None

    # -------- 4) num_channels / target_indices 最终确定 --------
    if test_dataset is not None:
        NUM_CHANNELS = int(test_dataset.num_channels)
        target_indices = getattr(test_dataset, "target_indices", None) or inferred_target_indices
    else:
        if feature_cols is not None:
            NUM_CHANNELS = len(feature_cols)
        else:
            print("❌ 无法确定 num_channels：没有可用 test_dataset，且没有 feature_cols.json。")
            print("   解决：1) 保证 config.csv_path 指向原训练 CSV；或 2) 在 results 下保存 feature_cols.json。")
            return
        target_indices = inferred_target_indices

    # 如果还没有 target_indices，就默认所有通道（不推荐，但能跑）
    if not target_indices:
        target_indices = list(range(NUM_CHANNELS))
        print("⚠️ [Predict] target_indices 为空，已降级为全部通道作为任务（不推荐）。")

    print(f"✅ Channels(C)={NUM_CHANNELS} | Tasks(T)={len(target_indices)}")

    # -------- 5) 构建模型（单模型 / MoE）--------
    used_experts = config.get("moe_experts", None)  # 训练时建议写入这个字段

    def build_model(num_channels: int):
        if model_name == "MoEDiffuser":
            if used_experts is None:
                print("⚠️ config.json 没有 moe_experts 字段，无法保证专家顺序一致。")
                print("   临时策略：按当前 registry 顺序全量组装（可能无法加载权重）。")
                expert_class_names = list(MODEL_REGISTRY.keys())
            else:
                expert_class_names = used_experts

            expert_instances = []
            for n in expert_class_names:
                if n not in MODEL_REGISTRY:
                    raise RuntimeError(f"❌ MoE expert '{n}' 不在 MODEL_REGISTRY，无法重建。")
                expert_instances.append(instantiate_model(MODEL_REGISTRY[n], seq_len, num_channels, DEVICE))

            return MoEDiffuser(
                expert_instances=expert_instances,
                seq_length=seq_len,
                num_channels=num_channels,
                device=DEVICE,
                target_indices=target_indices,   # ✅ 关键：传入任务通道
            ).to(DEVICE)

        # 单模型
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"❌ 未知模型: {model_name}（不在 registry）")
        return instantiate_model(MODEL_REGISTRY[model_name], seq_len, num_channels, DEVICE)

    model = build_model(NUM_CHANNELS)

    weights_path = os.path.join(experiment_folder, "model_weights.pth")
    if not os.path.exists(weights_path):
        print("❌ 找不到模型权重: model_weights.pth")
        return

    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    scheduler = DDPMScheduler(num_timesteps=1000, device=DEVICE)

    # =========================================================
    # 交互菜单
    # =========================================================
    while True:
        print("\n" + "=" * 60)
        print(f" 🚀 推理模式 | Model={model_name} | C={NUM_CHANNELS} | T={len(target_indices)} | Seq={seq_len}")
        print("=" * 60)
        print(" [1] 🏆 在测试集上评估 (Test Set Evaluation)")
        print(" [2] 🔮 预测新的 CSV 文件 (Predict New File)")
        print(" [q] 🚪 退出 (Quit)")

        choice = input("\n👉 请选择模式: ").strip().lower()
        if choice == "q":
            break

        # ------------------ 模式 1：test evaluation ------------------
        if choice == "1":
            if test_dataset is None:
                print("❌ 当前没有可用测试集（config.csv_path 不存在或 test_dataset 构建失败）")
                continue

            num_samples = min(len(test_dataset), 50)
            print(f"📊 测试集样本数: {len(test_dataset)}，评估前 {num_samples} 条（只算任务通道）...")

            maes, rmses = [], []
            per_mae_acc = None
            per_rmse_acc = None

            for i in range(num_samples):
                past_cl, true_future_cl = test_dataset[i]          # [C,L]
                past_bcl = past_cl.unsqueeze(0).to(DEVICE)          # [1,C,L]

                with torch.no_grad():
                    pred_bcl = scheduler.sample(model, past_bcl, seq_len)  # [1,C,L]

                # 统一转 [L,C]
                true_lc = _ensure_lc_from_cl(true_future_cl, "true_future")   # [L,C]
                pred_lc = _bcl_to_lc(pred_bcl, "pred_bcl")                    # [L,C]

                # inverse to raw（这里期望 dataset.inverse_transform 输入 [L,C]）
                if hasattr(test_dataset, "inverse_transform"):
                    true_raw = test_dataset.inverse_transform(true_lc)   # [L,C]
                    pred_raw = test_dataset.inverse_transform(pred_lc)   # [L,C]
                else:
                    true_raw, pred_raw = true_lc, pred_lc

                mae, rmse, per_mae, per_rmse = compute_metrics(true_raw, pred_raw, target_idx=target_indices)
                maes.append(mae)
                rmses.append(rmse)

                if per_mae_acc is None:
                    per_mae_acc = np.zeros(len(per_mae), dtype=float)
                    per_rmse_acc = np.zeros(len(per_rmse), dtype=float)
                per_mae_acc += np.array(per_mae)
                per_rmse_acc += np.array(per_rmse)

                if i % 10 == 0:
                    print(f"   Sample {i}: MAE={mae:.4f} RMSE={rmse:.4f}")

            print("\n" + "-" * 40)
            print(f"✅ 测试集评估报告 (Top {num_samples}) - 仅任务通道")
            print(f"   Overall MAE : {np.mean(maes):.4f}")
            print(f"   Overall RMSE: {np.mean(rmses):.4f}")

            per_mae_mean = per_mae_acc / num_samples
            per_rmse_mean = per_rmse_acc / num_samples
            print("   Per-Task-Channel MAE :", np.round(per_mae_mean, 4).tolist())
            print("   Per-Task-Channel RMSE:", np.round(per_rmse_mean, 4).tolist())
            print("-" * 40)

        # ------------------ 模式 2：predict new csv ------------------
        elif choice == "2":
            new_csv = input("📂 请输入 CSV 文件路径: ").strip().strip('"')
            if not os.path.exists(new_csv):
                print("❌ 文件不存在。")
                continue

            try:
                tmp_ds = build_dataset_with_train_assets(
                    seq_len=seq_len,
                    csv_path=new_csv,
                    mode="test",
                    scaler=scaler,
                    feature_cols=feature_cols,
                    target_cols=target_cols,
                    channels_first=True,
                    add_time_features=True,
                    add_cyc_features=True,
                )
                if len(tmp_ds) == 0:
                    print("⚠️ 文件有效样本不足（len=0）")
                    continue

                past_cl, _ = tmp_ds[len(tmp_ds) - 1]        # [C,L]
                past_bcl = past_cl.unsqueeze(0).to(DEVICE)  # [1,C,L]

                with torch.no_grad():
                    pred_bcl = scheduler.sample(model, past_bcl, seq_len)  # [1,C,L]

                # 统一 [L,C]
                past_lc = _ensure_lc_from_cl(past_cl, "past")    # [L,C]
                pred_lc = _bcl_to_lc(pred_bcl, "pred_bcl")       # [L,C]

                if hasattr(tmp_ds, "inverse_transform"):
                    past_raw = tmp_ds.inverse_transform(past_lc)  # [L,C]
                    pred_raw = tmp_ds.inverse_transform(pred_lc)  # [L,C]
                else:
                    past_raw, pred_raw = past_lc, pred_lc

                # 默认画“最后一个任务通道”
                # target_indices 是在训练实验中定义的任务通道索引（相对 feature_cols 的 index）
                # 这里画其中最后一个：比如 OT
                draw_ch = target_indices[-1] if target_indices else (pred_raw.shape[1] - 1)

                hist = np.asarray(past_raw)[:, draw_ch]
                fut = np.asarray(pred_raw)[:, draw_ch]

                plt.figure(figsize=(10, 5))
                plt.plot(range(seq_len), hist, label="History", linewidth=2)
                plt.plot(range(seq_len, 2 * seq_len), fut, label="Forecast", linestyle="--", linewidth=2)
                plt.title(f"Forecast: {os.path.basename(new_csv)} | draw_channel={draw_ch}")
                plt.legend()
                plt.grid(True, alpha=0.3)

                save_img = os.path.join(experiment_folder, "latest_forecast.png")
                plt.savefig(save_img)
                plt.close()
                print(f"📉 预测图已保存: {save_img}")

            except Exception as e:
                print(f"❌ 推理出错: {e}")
                import traceback
                traceback.print_exc()

        else:
            print("⚠️ 无效选择。")


if __name__ == "__main__":
    results_dir = "results"
    if not os.path.exists(results_dir):
        print(f"❌ 找不到 {results_dir}，请先训练。")
        raise SystemExit

    experiments = sorted([d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))])
    if not experiments:
        print("❌ results 下没有实验记录。")
        raise SystemExit

    print(f"\n🔎 发现 {len(experiments)} 个实验记录:")
    for i, exp in enumerate(experiments):
        print(f" [{i+1}] {exp}")

    idx_str = input("\n👉 请输入实验序号 (ID): ").strip()
    try:
        idx = int(idx_str) - 1
    except ValueError:
        print("❌ 输入无效。")
        raise SystemExit

    if not (0 <= idx < len(experiments)):
        print("❌ ID 越界。")
        raise SystemExit

    target_exp = os.path.join(results_dir, experiments[idx])
    predict(target_exp)
