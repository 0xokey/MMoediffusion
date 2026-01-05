import os
from pathlib import Path

# =================配置区域=================
# 这里列出你想忽略的文件夹或文件，让输出更清爽
IGNORE_LIST = {
    '.git', '__pycache__', '.idea', '.vscode', 'venv', 'env', 
    '.DS_Store', 'results', 'wandb'
}
# =========================================

def print_tree(dir_path: Path, prefix: str = ''):
    """
    递归打印目录树结构
    """
    # 1. 获取当前目录下的所有内容
    try:
        # 过滤掉忽略列表里的，并按名称排序
        contents = [
            x for x in dir_path.iterdir() 
            if x.name not in IGNORE_LIST and not x.name.startswith('.')
        ]
        contents.sort(key=lambda x: (x.is_file(), x.name)) # 文件夹排前面，文件排后面
    except PermissionError:
        print(f"{prefix}[Permission Denied]")
        return

    # 2. 遍历打印
    pointers = [('├── ', '│   '), ('└── ', '    ')]
    
    for i, path in enumerate(contents):
        is_last = (i == len(contents) - 1)
        pointer, extension = pointers[is_last]
        
        # 打印当前节点
        print(f"{prefix}{pointer}{path.name}")
        
        # 如果是文件夹，递归进入
        if path.is_dir():
            print_tree(path, prefix + extension)

def main():
    # 获取当前脚本所在的目录
    root_dir = Path('.')
    
    print(f"\n📁 项目结构扫描: {root_dir.resolve().name}")
    print("=" * 40)
    print(".")
    
    # 开始打印
    print_tree(root_dir)
    
    print("=" * 40)
    print("✅ 扫描完成。")

if __name__ == "__main__":
    main()