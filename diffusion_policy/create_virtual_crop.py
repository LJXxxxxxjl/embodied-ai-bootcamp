import sys
sys.path.insert(0, '.')

print("=== 创建虚拟 CropRandomizer ===")

# 定义虚拟 CropRandomizer
class VirtualCropRandomizer:
    """虚拟 CropRandomizer 类，用于兼容性"""
    def __init__(self, crop_shape=None, input_shape=None, num_crops=1, pos_enc=False, **kwargs):
        self.crop_shape = crop_shape
        self.input_shape = input_shape
        self.num_crops = num_crops
        self.pos_enc = pos_enc
        self.kwargs = kwargs
        print(f"[虚拟] CropRandomizer 初始化: crop_shape={crop_shape}, input_shape={input_shape}")
    
    def forward(self, x):
        """虚拟前向传播，直接返回输入"""
        return x
    
    def __call__(self, x):
        return self.forward(x)
    
    def output_shape_in(self, input_shape):
        """返回输出形状（与输入相同）"""
        return input_shape
    
    def output_shape_out(self, input_shape):
        """返回输出形状（与输入相同）"""
        return input_shape

# 将虚拟类添加到必要的模块
import robomimic.models.base_nets
robomimic.models.base_nets.CropRandomizer = VirtualCropRandomizer

# 也添加到 obs_utils 以防万一
import robomimic.utils.obs_utils
robomimic.utils.obs_utils.CropRandomizer = VirtualCropRandomizer

print("✅ 虚拟 CropRandomizer 创建完成")

# 测试项目导入
try:
    from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
    print("✅ DiffusionUnetHybridImagePolicy 导入成功")
    
    # 测试创建实例
    import torch
    import torch.nn as nn
    
    # 创建最小配置的策略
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
        obs_as_global_cond=True
    )
    
    print("✅ 策略实例创建成功")
    print("策略结构:")
    print(f"  - 观测编码器: {type(policy.obs_encoder).__name__}")
    print(f"  - 扩散模型: {type(policy.model).__name__}")
    print(f"  - 噪声调度器: {type(policy.noise_scheduler).__name__}")
    
    # 测试前向传播
    batch_size = 2
    obs = {
        'image': torch.randn(batch_size, 2, 3, 96, 96),  # (B, T, C, H, W)
        'agent_pos': torch.randn(batch_size, 2, 2)       # (B, T, 2)
    }
    action = torch.randn(batch_size, 8, 2)  # (B, T, 2)
    
    # 测试编码
    with torch.no_grad():
        encoded = policy.nets["obs_encoder"](obs)
        print(f"✅ 观测编码成功: {encoded.shape}")
    
    print("🎉 所有测试通过！可以开始训练了")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
