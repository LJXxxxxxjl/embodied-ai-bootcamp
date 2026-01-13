import sys
sys.path.insert(0, '.')

print("=" * 60)
print("开始 Diffusion Policy 训练")
print("=" * 60)

# 1. 修复 CropRandomizer
class VirtualCropRandomizer:
    def __init__(self, **kwargs): 
        self.kwargs = kwargs
    def forward(self, x): return x
    def __call__(self, x): return x

import robomimic.models.base_nets
robomimic.models.base_nets.CropRandomizer = VirtualCropRandomizer
print("✅ CropRandomizer 修复完成")

# 2. 使用 Hydra 配置
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="diffusion_policy/config", config_name="image_pusht_diffusion_policy_cnn")
def main(cfg: DictConfig):
    print("配置加载成功")
    print(f"训练周期: {cfg.training.num_epochs}")
    print(f"批次大小: {cfg.training.batch_size}")
    print(f"设备: {cfg.training.device}")
    
    # 3. 导入并运行训练
    from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
    
    print("\\n创建 Workspace...")
    workspace = TrainDiffusionUnetHybridWorkspace(cfg)
    print("Workspace 创建成功")
    
    print("\\n开始训练...")
    workspace.train()
    
    print("\\n🎉 训练完成！")

if __name__ == "__main__":
    # 设置训练参数
    import sys
    sys.argv[1:] = [
        "training.num_epochs=1",
        "training.batch_size=2", 
        "training.debug=true"
    ]
    
    try:
        main()
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
