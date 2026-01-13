import yaml
from omegaconf import OmegaConf

config_path = "diffusion_policy/config/image_pusht_diffusion_policy_cnn.yaml"

print("=== 测试修复后的配置 ===")

# 测试YAML解析
try:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print("✅ YAML解析成功")
    print("配置键:", list(config.keys()))
except Exception as e:
    print(f"❌ YAML解析失败: {e}")

# 测试OmegaConf解析
try:
    config = OmegaConf.load(config_path)
    print("✅ OmegaConf加载成功")
    print("配置结构:")
    print(OmegaConf.to_yaml(config))
except Exception as e:
    print(f"❌ OmegaConf加载失败: {e}")
