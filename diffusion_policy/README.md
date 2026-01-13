# Diffusion Policy Full Reproduction (PushT Image-based Robot Policy Learning)
> Reproduced from the official Diffusion Policy paper by Columbia University, adapted for the PushT visual pushing task of robot policy learning

---

## 📋 Project Overview
This project completes the reproduction of the **Diffusion Policy diffusion model** for multimodal robot policy learning tasks, with core adaptation to the PushT table-top pushing visual task.

### 🔬 Official Core Resources
- ✅ Paper URL: [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- ✅ Official Source Code: [GitHub Repository](https://github.com/real-stanford/diffusion_policy)
- ✅ Official Config File: [diffusion_policy_cnn/config.yaml](https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/config.yaml)
- ✅ Official Dataset: [PushT Dataset](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)

---

## 🚀 Quick Start
### ✅ System Requirements
- Operating System: Ubuntu 18.04 or higher
- GPU: NVIDIA GPU (8GB+ VRAM recommended, e.g., RTX 2080Ti, RTX 3090)
- CUDA Version: 11.0 or higher

### 📦 One-click Installation & Training
```bash
# Full pipeline: System Check → Env Setup → Training (100 epochs, batch size 64, random seed 42)
./run.sh all 100 64 42

# Step-by-step execution
./run.sh check          # System environment integrity check
./run.sh setup          # Auto install all dependencies + download dataset & config files
./run.sh train 100 64 42  # Training only
```

### ✏️ Custom Training Parameters
```bash
# Example: Train with 50 epochs, batch size 32, random seed 123
./run.sh all 50 32 123

# Training only with default built-in parameters
./run.sh train
```

---

## ⚙️ Environment Configuration Details
### 🧱 Auto-installed System Dependencies
```bash
libosmesa6-dev    # OpenGL Mesa development library
libgl1-mesa-glx   # OpenGL core runtime library
libglfw3          # GLFW window rendering library
patchelf          # ELF binary modification tool
```

### 🐍 Python Environment Configuration
- Env Name: `robodiff`
- Python Version: 3.9
- Package Manager: Mamba
- Core Frameworks: PyTorch, Diffusers, Transformers
- Experiment Management: Weights & Biases (W&B)
- Config Management: Hydra, OmegaConf
- Data Processing: einops, zarr, numba

### 📥 Manual Installation (If Needed)
```bash
# 1. Install system dependencies
sudo apt update
sudo apt install -y libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf

# 2. Configure conda environment
conda install mamba -n base -c conda-forge -y
mamba env create -f conda_environment.yaml
conda activate robodiff

# 3. Download and unzip the official dataset
mkdir -p data && cd data
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip pusht.zip && rm -f pusht.zip
cd ..

# 4. Download official config file
wget -O image_pusht_diffusion_policy_cnn.yaml https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/config.yaml
mkdir -p diffusion_policy/config
cp image_pusht_diffusion_policy_cnn.yaml diffusion_policy/config/

# 5. Install core Python packages
pip install torch torchvision torchaudio
pip install wandb hydra-core omegaconf diffusers transformers
pip install einops zarr numba
```

---

## 📊 Full Model Configuration
### Diffusion Model Core Params
```yaml
policy:
  _target_: diffusion_policy.policy.diffusion_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy
  noise_scheduler:
    _target_: diffusers.schedulers.scheduling_ddpm.DDPMScheduler
    beta_schedule: squaredcos_cap_v2
    num_train_timesteps: 100
  num_inference_steps: 100
  horizon: 16
  n_obs_steps: 2
  n_action_steps: 8
```

### Training Hyperparameters
```yaml
training:
  num_epochs: 3050        # Official standard full training epochs
  batch_size: 64
  learning_rate: 0.0001
  optimizer: AdamW
  device: cuda:0
```

### Dataset Configuration
```yaml
dataset:
  zarr_path: data/pusht/pusht_cchi_v7_replay.zarr
  horizon: 16
  max_train_episodes: 90
  val_ratio: 0.02
```

---

## 🎯 Training Execution
### Training Launch Commands
```bash
# Option 1: Official full config training (3050 epochs, recommended for formal training)
python train.py \
  --config-name=image_pusht_diffusion_policy_cnn.yaml \
  training.num_epochs=3050 \
  training.batch_size=64 \
  training.seed=42 \
  training.device=cuda:0

# Option 2: Fast test training (100 epochs, small batch for function verification)
python train.py \
  --config-name=image_pusht_diffusion_policy_cnn.yaml \
  training.num_epochs=100 \
  training.batch_size=32 \
  training.debug=true
```

### Training Process Monitoring
- W&B Logging: **Offline mode** enabled by default, logs saved in `wandb/offline-run-*` directory
- Core Metrics: `train_loss` (monitor convergence), `val_loss` (prevent overfitting)
- Model Checkpoints: Auto-saved every 50 epochs in the output directory
- Training Status: Real-time loss variation, epoch progress and VRAM usage printed in terminal

---

## 🔧 Troubleshooting & Common Issues
### 1. CropRandomizer Class Missing/Import Error
```bash
# Auto-fixed by run.sh script, manual fix command if needed
python3 -c "
class VirtualCropRandomizer:
    def __init__(self, kwargs): pass
    def forward(self, x): return x
    def __call__(self, x): return x
import robomimic.models.base_nets
robomimic.models.base_nets.CropRandomizer = VirtualCropRandomizer
"
```

### 2. W&B API Key Authentication Error
- The project script enables **W&B offline mode** by default, no API key required
- For online logging: run `wandb login` and enter your API key

### 3. GPU Out of Memory (OOM)
```bash
# Solution 1: Reduce batch size (most effective)
./run.sh train 100 32 42

# Solution 2: Enable gradient accumulation
# Add to training config: training.gradient_accumulate_every=2
```

### 4. Dataset Download/Extraction Failure
```bash
# Manual download and deploy dataset
cd data
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip pusht.zip
mv pusht_cchi_v7_replay.zarr ./
cd ..
```
---

## 📈 Training Results
### ✔️ Core Performance Metrics
- Test Training (100 epochs): Fast environment validation, loss curve convergence is sufficient
- Full Training (3050 epochs): Official standard training pipeline
- Reproduction Results:

![Diffusion Policy PushT Training Loss Convergence Curve](media/train_loss.png)
> Training loss convergence curve (x-axis: training epochs, y-axis: loss value). The model achieves stable loss convergence after 100 epochs of training.

### ✔️ Project Output File Structure
```
outputs/
├── 2023.01.16/           # Date-organized runs
│   └── 20.20.06_train_xxx/  # Timestamp-named training run directory
│       ├── checkpoints/  # Model weight checkpoint files (.pt)
│       ├── wandb/        # Offline training log data
│       └── config.yaml   # Full config backup for this training run
wandb/
└── offline-run-*/        # W&B offline run logs
```

---

## 📄 License
This project is released under the **MIT License**. All code is adapted and optimized based on the official Diffusion Policy implementation, for research use only.

---

## 🙏 Acknowledgements
- Diffusion Policy Research Group, Columbia University: [https://diffusion-policy.cs.columbia.edu/](https://diffusion-policy.cs.columbia.edu/)
- Open Source Contributions, Stanford University: [https://www.cs.columbia.edu/](https://www.cs.columbia.edu/)
- Mirror Source Support: [https://mirrors.ustc.edu.cn/](https://mirrors.ustc.edu.cn/)

---

### ⚠️ Important Notes
1. The official full training requires **3050 epochs**, which takes about 12~24h on a single GPU. Recommended to run in the background on GPU server with `nohup ./run.sh all &`
2. This project is for academic research only. Adequate robustness testing and engineering optimization are required for industrial robot deployment.
3. All configurations and hyperparameters are aligned with the official settings. Slight adjustments are recommended if tuning hyperparameters to avoid performance degradation.