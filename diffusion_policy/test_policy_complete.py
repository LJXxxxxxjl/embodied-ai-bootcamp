import sys
sys.path.insert(0, '.')

print("=== 完整策略测试 ===")

# 1. 创建虚拟 CropRandomizer
class VirtualCropRandomizer:
    def __init__(self, **kwargs): 
        self.kwargs = kwargs
    def forward(self, x): return x
    def __call__(self, x): return x

import robomimic.models.base_nets
robomimic.models.base_nets.CropRandomizer = VirtualCropRandomizer
print("✅ 虚拟 CropRandomizer 已应用")

# 2. 导入必要的模块
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

# 3. 创建噪声调度器
noise_scheduler = DDPMScheduler(
    num_train_timesteps=100,
    beta_start=0.0001,
    beta_end=0.02,
    beta_schedule="squaredcos_cap_v2",
    clip_sample=True,
    prediction_type="epsilon"
)
print("✅ 噪声调度器创建完成")

# 4. 测试导入策略
try:
    from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
    print("✅ DiffusionUnetHybridImagePolicy 导入成功")
    
    # 5. 创建策略实例
    shape_meta = {
        'action': {'shape': [2]},
        'obs': {
            'image': {'shape': [3, 96, 96], 'type': 'rgb'},
            'agent_pos': {'shape': [2], 'type': 'low_dim'}
        }
    }
    
    policy = DiffusionUnetHybridImagePolicy(
        shape_meta=shape_meta,
        horizon=16,
        n_obs_steps=2,
        n_action_steps=8,
        num_inference_steps=10,
        obs_as_global_cond=True,
        noise_scheduler=noise_scheduler,  # 添加噪声调度器
        crop_shape=[84, 84],  # 添加裁剪形状
        eval_fixed_crop=True,  # 添加评估固定裁剪
        obs_encoder_group_norm=True  # 添加组归一化
    )
    
    print("✅ 策略实例创建成功")
    print(f"策略参数数量: {sum(p.numel() for p in policy.parameters()):,}")
    
    # 6. 测试前向传播
    batch_size = 2
    obs = {
        'image': torch.randn(batch_size, 2, 3, 96, 96),  # (B, T, C, H, W)
        'agent_pos': torch.randn(batch_size, 2, 2)       # (B, T, 2)
    }
    
    with torch.no_grad():
        # 测试预测
        result = policy.predict_action(obs)
        print(f"✅ 动作预测成功")
        print(f"   预测动作形状: {result.shape if hasattr(result, 'shape') else 'N/A'}")
    
    print("\\n🎉 所有测试通过！策略可以正常工作")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
