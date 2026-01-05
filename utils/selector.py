import os
import sys
import importlib
import inspect
import torch.nn as nn
from torch.utils.data import Dataset


# ==========================================
# 1. 扫描并选择 数据集 (Dataset)
# ==========================================
def scan_datasets(data_dir="datasets"):
    """扫描 datasets 目录下所有继承自 Dataset 的类"""
    available_datasets = []
    
    # 检查目录
    if not os.path.exists(data_dir):
        print(f"Error: Directory '{data_dir}' not found.")
        return []

    # 遍历文件
    for filename in os.listdir(data_dir):
        if filename.endswith(".py") and filename != "__init__.py":
            module_name = f"{data_dir}.{filename[:-3]}"
            try:
                module = importlib.import_module(module_name)
                # 检查类
                for name, obj in inspect.getmembers(module, inspect.isclass):
                    # 必须是 Dataset 子类，且定义在当前文件中
                    if issubclass(obj, Dataset) and obj.__module__ == module_name:
                        available_datasets.append({
                            "name": name,
                            "class": obj,
                            "file": filename
                        })
            except Exception as e:
                print(f"Skipping dataset {filename}: {e}")
    return available_datasets

def select_dataset():
    """交互式选择数据集"""
    print("\n" + "="*40)
    print("   1. 📂 Scanning Datasets (扫描数据集)...")
    print("="*40)
    
    datasets = scan_datasets("datasets")
    
    if not datasets:
        print("No datasets found!")
        sys.exit(1)

    for idx, d in enumerate(datasets):
        print(f" [{idx+1}] {d['name']}  (in {d['file']})")
    
    while True:
        try:
            choice = input("\n👉 Select a DATASET number: ")
            idx = int(choice) - 1
            if 0 <= idx < len(datasets):
                selected = datasets[idx]
                print(f"✅ Selected Dataset: {selected['name']}")
                return selected['class'], selected['name']
            else:
                print("Invalid number.")
        except ValueError:
            print("Please enter a number.")

# ==========================================
# 2. 扫描并选择 模型 (Network)
# ==========================================
def scan_models(model_dir="network"):
    """扫描 network 目录下所有继承自 nn.Module 的类"""
    available_models = []
    
    if not os.path.exists(model_dir):
        print(f"Error: Directory '{model_dir}' not found.")
        return []

    for filename in os.listdir(model_dir):
        if filename.endswith(".py") and filename != "__init__.py":
            module_name = f"{model_dir}.{filename[:-3]}"
            try:
                module = importlib.import_module(module_name)
                for name, obj in inspect.getmembers(module, inspect.isclass):
                    # 必须是 nn.Module 子类，定义在当前文件
                    if issubclass(obj, nn.Module) and obj.__module__ == module_name:
                        # 排除辅助类 (Block, Embedding)
                        if "Block" not in name and "Embedding" not in name:
                            available_models.append({
                                "name": name,
                                "class": obj,
                                "file": filename
                            })
            except Exception as e:
                print(f"Skipping model {filename}: {e}")
    return available_models

def select_model(seq_len, device):
    """交互式选择模型并实例化"""
    print("\n" + "="*40)
    print("   2. 🧠 Scanning Networks (扫描神经网络)...")
    print("="*40)
    
    models = scan_models("network")
    
    if not models:
        print("No models found!")
        sys.exit(1)

    for idx, m in enumerate(models):
        print(f" [{idx+1}] {m['name']}  (in {m['file']})")
    
    while True:
        try:
            choice = input("\n👉 Select a NETWORK number: ")
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                selected = models[idx]
                print(f"✅ Selected Network: {selected['name']}")
                # 直接实例化并返回
                return selected['class'](seq_length=seq_len).to(device), selected['name']
            else:
                print("Invalid number.")
        except ValueError:
            print("Please enter a number.")

# ==========================================
# 3. 扫描并选择 CSV 文件 (新增功能)
# ==========================================
def select_csv_file(csv_dir="csv_data"):
    print("\n" + "-"*40)
    print("   📂 Scanning CSV files (扫描 CSV 文件)...")
    print("-"*40)
    
    # 1. 如果目录不存在，创建并报错停止
    if not os.path.exists(csv_dir):
        os.makedirs(csv_dir)
        print(f"⚠️  已自动创建文件夹: {csv_dir}")
        print(f"❌  请将你的 .csv 文件放入 '{csv_dir}' 文件夹后，重新运行程序！")
        sys.exit(1) # <--- 强制退出

    csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
    
    # 2. 如果目录存在但没有文件，报错停止
    if not csv_files:
        print(f"⚠️  '{csv_dir}' 文件夹是空的！")
        print(f"❌  请放入 .csv 文件后重新运行。")
        sys.exit(1) # <--- 强制退出

    # 3. 过滤出 csv 文件
    csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"⚠️  No .csv files found in '{csv_dir}'!")
        print("Please add some CSV files and try again.")
        sys.exit(1)

    # 4. 列出文件
    for idx, f in enumerate(csv_files):
        print(f" [{idx+1}] {f}")
    
    # 5. 交互选择
    while True:
        try:
            choice = input("\n👉 Select a CSV file number: ")
            idx = int(choice) - 1
            if 0 <= idx < len(csv_files):
                selected_file = csv_files[idx]
                full_path = os.path.join(csv_dir, selected_file)
                print(f"✅ Selected Data File: {selected_file}")
                return full_path
            else:
                print("Invalid number.")
        except ValueError:
            print("Please enter a number.")