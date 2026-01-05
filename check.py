import os

# === 配置区域 ===
# 输出文件名
OUTPUT_FILE = "project_context.txt"

# 需要读取的文件后缀 (只读取代码和配置，不读数据)
ALLOWED_EXTENSIONS = {'.py', '.json', '.yaml', '.sh', '.md'}

# 需要忽略的文件夹 (防止读取大量无关数据)
IGNORE_DIRS = {
    '__pycache__', '.git', '.idea', '.vscode', 
    'results',      # 忽略训练结果图和权重
    'csv_data',     # 忽略巨大的数据文件
    'data', 
    'checkpoints'
}

# 需要忽略的具体文件
IGNORE_FILES = {
    'project_context.txt', # 别把自己读进去了
    'pack_project.py',     # 别读脚本自己
    'make_clean_data.py'   # 刚才的一次性脚本也可以不读
}

def pack_project():
    root_dir = os.getcwd()
    print(f"📦 开始扫描项目: {root_dir}")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
        # 1. 先写入项目结构树
        outfile.write("="*50 + "\n")
        outfile.write(f"📂 PROJECT STRUCTURE (Root: {os.path.basename(root_dir)})\n")
        outfile.write("="*50 + "\n")
        
        for root, dirs, files in os.walk(root_dir):
            # 过滤忽略的文件夹
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
            
            level = root.replace(root_dir, '').count(os.sep)
            indent = ' ' * 4 * (level)
            outfile.write(f"{indent}├── {os.path.basename(root)}/\n")
            subindent = ' ' * 4 * (level + 1)
            for f in files:
                if f not in IGNORE_FILES and not f.endswith('.pyc'):
                    outfile.write(f"{subindent}└── {f}\n")
        
        outfile.write("\n\n" + "="*50 + "\n")
        outfile.write("📄 FILE CONTENTS\n")
        outfile.write("="*50 + "\n\n")

        # 2. 遍历读取文件内容
        file_count = 0
        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
            
            for file in files:
                if file in IGNORE_FILES: continue
                
                # 检查后缀
                _, ext = os.path.splitext(file)
                if ext.lower() not in ALLOWED_EXTENSIONS: continue

                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, root_dir)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        
                    # 写入分隔符和文件名，方便 AI 识别
                    outfile.write(f"\n{'='*20} START OF FILE: {rel_path} {'='*20}\n")
                    outfile.write(content)
                    outfile.write(f"\n{'='*20} END OF FILE: {rel_path} {'='*20}\n")
                    file_count += 1
                    print(f"   + 已添加: {rel_path}")
                    
                except Exception as e:
                    print(f"   ! 读取失败 (跳过): {rel_path} - {e}")

    print("-" * 40)
    print(f"✅ 打包完成！共处理 {file_count} 个文件。")
    print(f"👉 请将生成的 [{OUTPUT_FILE}] 发送给 AI。")
    print("-" * 40)

if __name__ == '__main__':
    pack_project()