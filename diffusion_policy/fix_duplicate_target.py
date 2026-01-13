import yaml
import os

config_path = "diffusion_policy/config/image_pusht_diffusion_policy_cnn.yaml"

print("=== 修复重复的 _target_ 键 ===")

# 读取原始文件内容
with open(config_path, 'r') as f:
    lines = f.readlines()

print("原始文件前10行:")
for i, line in enumerate(lines[:10]):
    print(f"{i+1}: {line.rstrip()}")

# 查找并删除重复的 _target_ 行
target_count = 0
cleaned_lines = []

for line in lines:
    if line.strip().startswith('_target_:'):
        target_count += 1
        if target_count == 1:
            # 保留第一个 _target_
            cleaned_lines.append(line)
        else:
            print(f"删除重复的 _target_ 行: {line.strip()}")
    else:
        cleaned_lines.append(line)

# 写入修复后的文件
with open(config_path, 'w') as f:
    f.writelines(cleaned_lines)

print(f"✅ 修复完成，删除了 {target_count - 1} 个重复的 _target_ 行")

# 验证修复
print("\\n修复后的文件前10行:")
with open(config_path, 'r') as f:
    lines = f.readlines()
    for i, line in enumerate(lines[:10]):
        print(f"{i+1}: {line.rstrip()}")
