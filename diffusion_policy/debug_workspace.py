import hydra
from omegaconf import OmegaConf, DictConfig
import torch
import torch.nn as nn
import sys
import os

# 设置工作目录
os.chdir('/root/diffusion_policy')

# 使用原始配置文件
@hydra.main(config_path="config", config_name="image_pusht_diffusion_policy_cnn_correct", version_base=None)
def debug(cfg: DictConfig):
    print("Configuration loaded:")
    print(f"cfg.optimizer type: {type(cfg.optimizer)}")
    print(f"cfg.optimizer content: {cfg.optimizer}")
    
    # 模拟代码中的调用
    from hydra.utils import instantiate
    
    # 创建模拟模型
    model = nn.Linear(10, 1)
    
    print("\nTrying hydra.utils.instantiate...")
    try:
        optimizer = instantiate(
            cfg.optimizer, 
            params=model.parameters()
        )
        print(f"✓ Success: {type(optimizer)}")
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        
    # 检查是否是 DictConfig
    print(f"\nIs DictConfig? {isinstance(cfg.optimizer, DictConfig)}")
    print(f"Has _target_? {'_target_' in cfg.optimizer}")

if __name__ == "__main__":
    debug()
