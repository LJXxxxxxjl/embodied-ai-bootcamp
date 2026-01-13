import hydra
from omegaconf import DictConfig, OmegaConf
import os
import sys

# 切换到正确的目录
os.chdir('/root/diffusion_policy')

@hydra.main(config_path="config", config_name="image_pusht_diffusion_policy_cnn", version_base=None)
def test_load(cfg: DictConfig):
    print("Configuration loaded successfully!")
    print("\nConfig structure:")
    
    # 尝试访问 policy.parameters
    try:
        params = cfg.policy.parameters
        print(f"✓ Found policy.parameters: {params}")
    except Exception as e:
        print(f"✗ Error accessing policy.parameters: {e}")
        
        # 查看 cfg 的实际结构
        print("\nFull config keys:")
        for key in cfg.keys():
            print(f"  - {key}")
            
        if 'policy' in cfg:
            print("\nPolicy keys:")
            for key in cfg.policy.keys():
                print(f"  - {key}")
    
    # 保存解析后的配置
    with open('loaded_config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)
    print("\nSaved resolved config to loaded_config.yaml")

if __name__ == "__main__":
    # 设置环境变量确保完整错误输出
    os.environ['HYDRA_FULL_ERROR'] = '1'
    test_load()
