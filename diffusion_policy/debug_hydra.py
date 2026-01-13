import hydra
from hydra import initialize, compose
from omegaconf import OmegaConf

print("=== Hydra配置诊断 ===")

# 初始化Hydra
with initialize(config_path="diffusion_policy/config", version_base=None):
    try:
        # 尝试加载配置
        cfg = compose(config_name="image_pusht_diffusion_policy_cnn")
        print("✅ 配置加载成功")
        print("配置结构:")
        print(OmegaConf.to_yaml(cfg))
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        
        # 查看可用的配置文件
        import os
        config_dir = "diffusion_policy/config"
        if os.path.exists(config_dir):
            print(f"配置文件列表:")
            for f in os.listdir(config_dir):
                if f.endswith('.yaml'):
                    print(f"  - {f}")
