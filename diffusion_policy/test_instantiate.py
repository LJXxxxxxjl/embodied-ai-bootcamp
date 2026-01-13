import hydra
from omegaconf import OmegaConf, DictConfig
import torch
import torch.nn as nn

# 测试配置
test_config = {
    'optimizer': {
        '_target_': 'torch.optim.AdamW',
        'lr': 0.0001,
        'betas': [0.95, 0.999],
        'weight_decay': 1.0e-06
    }
}

cfg = OmegaConf.create(test_config)
model = nn.Linear(10, 1)

print("Testing hydra.utils.instantiate...")
try:
    optimizer = hydra.utils.instantiate(
        cfg.optimizer, 
        params=model.parameters()
    )
    print(f"Success! Optimizer created: {type(optimizer)}")
    print(f"Optimizer config: {cfg.optimizer}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
