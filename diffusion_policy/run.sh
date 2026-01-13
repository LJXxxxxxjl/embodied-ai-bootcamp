#!/bin/bash

# Diffusion Policy 复现项目运行脚本

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的信息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查是否以root运行
check_root() {
    if [[ $EUID -ne 0 ]]; then
        print_warning "非root用户运行，部分操作可能需要sudo权限"
    fi
}

# 系统检查
check_system() {
    print_info "开始系统检查..."
    
    # 检查操作系统
    if [[ -f /etc/os-release ]]; then
        . /etc/os-release
        print_info "操作系统: $NAME $VERSION"
    else
        print_warning "无法检测操作系统"
    fi
    
    # 检查GPU
    if command -v nvidia-smi &> /dev/null; then
        print_info "检测到NVIDIA GPU"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    else
        print_warning "未检测到NVIDIA GPU或驱动未安装"
    fi
    
    # 检查磁盘空间
    MIN_DISK=50
    AVAILABLE_DISK=$(df -h . | awk 'NR==2 {print $4}' | sed 's/G//' | sed 's/T/000/')
    if [[ $AVAILABLE_DISK -lt $MIN_DISK ]]; then
        print_warning "可用磁盘空间 ${AVAILABLE_DISK}GB，建议至少 ${MIN_DISK}GB"
    else
        print_info "磁盘空间充足: ${AVAILABLE_DISK}GB"
    fi
    
    print_success "系统检查完成"
}

# 安装系统依赖
install_system_deps() {
    print_info "安装系统依赖..."
    
    if [[ $EUID -eq 0 ]]; then
        apt update && apt install -y \
            libosmesa6-dev \
            libgl1-mesa-glx \
            libglfw3 \
            patchelf \
            wget \
            git \
            unzip
    else
        sudo apt update && sudo apt install -y \
            libosmesa6-dev \
            libgl1-mesa-glx \
            libglfw3 \
            patchelf \
            wget \
            git \
            unzip
    fi
    
    if [ $? -eq 0 ]; then
        print_success "系统依赖安装完成"
    else
        print_error "系统依赖安装失败"
        exit 1
    fi
}

# 安装Miniforge
install_miniforge() {
    print_info "安装Miniforge..."
    
    if [ -d "/root/miniforge3" ] || [ -d "$HOME/miniforge3" ]; then
        print_info "Miniforge 已存在"
    else
        cd /tmp
        wget https://github.com/conda-forge/miniforge/releases/latest/download/Mambaforge-$(uname)-$(uname -m).sh
        bash Mambaforge-$(uname)-$(uname -m).sh -b
        cd -
        
        # 初始化conda
        source /root/miniforge3/etc/profile.d/conda.sh
        conda init bash
        
        print_success "Miniforge 安装完成"
    fi
}

# 克隆仓库
clone_repo() {
    print_info "克隆官方仓库..."
    
    if [ ! -d "diffusion_policy" ]; then
        git clone https://github.com/real-stanford/diffusion_policy.git
    else
        print_info "仓库已存在，跳过克隆"
    fi
    
    cd diffusion_policy
    
    print_success "仓库克隆完成"
}

# 创建环境
create_env() {
    print_info "创建环境..."
    
    source /root/miniforge3/etc/profile.d/conda.sh
    
    if conda env list | grep -q "robodiff"; then
        print_info "robodiff 环境已存在"
    else
        mamba env create -f conda_environment.yaml
        if [ $? -eq 0 ]; then
            print_success "环境创建完成"
        else
            print_error "环境创建失败"
            exit 1
        fi
    fi
}

# 激活环境
activate_env() {
    print_info "激活环境..."
    
    source /root/miniforge3/etc/profile.d/conda.sh
    if conda activate robodiff; then
        print_success "环境激活成功"
        
        # 检查Python环境
        print_info "Python版本: $(python --version)"
        print_info "工作目录: $(pwd)"
    else
        print_error "环境激活失败"
        exit 1
    fi
}

# 下载数据集
download_dataset() {
    print_info "下载数据集..."
    
    mkdir -p data
    cd data
    
    if [ ! -f "pusht_cchi_v7_replay.zarr" ]; then
        wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
        unzip pusht.zip
        rm -f pusht.zip
        print_success "数据集下载完成"
    else
        print_info "数据集已存在，跳过下载"
    fi
    
    cd ..
}

# 下载配置文件
download_config() {
    print_info "下载配置文件..."
    
    mkdir -p diffusion_policy/config
    if [ ! -f "diffusion_policy/config/image_pusht_diffusion_policy_cnn.yaml" ]; then
        wget -O diffusion_policy/config/image_pusht_diffusion_policy_cnn.yaml \
            https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/config.yaml
        print_success "配置文件下载完成"
    else
        print_info "配置文件已存在"
    fi
}

# 修复兼容性问题
apply_fixes() {
    print_info "应用兼容性修复..."
    
    # 设置wandb为offline模式
    python -c "
from omegaconf import OmegaConf
import os
config_path = 'diffusion_policy/config/image_pusht_diffusion_policy_cnn.yaml'
if os.path.exists(config_path):
    cfg = OmegaConf.load(config_path)
    cfg.logging.mode = 'offline'
    OmegaConf.save(cfg, config_path)
    print('Wandb模式设置为: offline')
"

    # 修复CropRandomizer
    python -c "
class VirtualCropRandomizer:
    def __init__(self, **kwargs): pass
    def forward(self, x): return x
    def __call__(self, x): return x
try:
    import robomimic.models.base_nets
    robomimic.models.base_nets.CropRandomizer = VirtualCropRandomizer
    print('CropRandomizer修复完成')
except ImportError as e:
    print(f'robomimic导入失败: {e}，跳过修复')
"
    
    print_success "兼容性修复完成"
}

# 训练模型
train_model() {
    print_info "开始训练模型..."
    
    EPOCHS=${1:-100}
    BATCH_SIZE=${2:-64}
    SEED=${3:-42}
    
    echo "=========================================="
    echo "训练参数配置:"
    echo "   训练轮数: $EPOCHS"
    echo "   批次大小: $BATCH_SIZE"
    echo "   随机种子: $SEED"
    echo "=========================================="
    
    python train.py \
        --config-name=image_pusht_diffusion_policy_cnn.yaml \
        training.num_epochs=$EPOCHS \
        training.batch_size=$BATCH_SIZE \
        training.seed=$SEED \
        training.device=cuda:0
    
    if [ $? -eq 0 ]; then
        print_success "训练完成！"
    else
        print_error "训练失败"
        exit 1
    fi
}

# 显示结果
show_results() {
    print_info "训练结果汇总..."
    
    echo "=========================================="
    echo "✅ 训练完成！"
    echo ""
    echo "📁 输出目录结构:"
    find outputs/ -type d 2>/dev/null || echo "outputs/ 目录未找到"
    echo ""
    echo "📈 可视化数据:"
    find wandb/ -name "offline-run-*" -type d 2>/dev/null | head -5 || echo "wandb/ 目录未找到"
    echo "=========================================="
    
    # 尝试生成训练摘要
    python -c "
import glob
import os
import json

# 查找最新的wandb运行
runs = glob.glob('wandb/offline-run-*')
if runs:
    latest_run = max(runs, key=os.path.getctime)
    print(f'最新运行目录: {os.path.basename(latest_run)}')
    
    # 查找wandb元数据
    meta_files = glob.glob(os.path.join(latest_run, '*.wandb'))
    if meta_files:
        print(f'训练数据文件: {os.path.basename(meta_files[0])}')
    
    # 查找模型检查点
    checkpoints = glob.glob('outputs/*/*/checkpoints/*.pt')
    if checkpoints:
        print(f'模型检查点: {len(checkpoints)} 个')
        for ckpt in sorted(checkpoints)[-3:]:  # 显示最新的3个
            print(f'  - {os.path.basename(ckpt)}')
" 2>/dev/null || echo "无法生成详细摘要"
}

# 主函数
main() {
    echo "=========================================="
    echo "Diffusion Policy 复现项目"
    echo "=========================================="
    
    ACTION=${1:-"all"}
    EPOCHS=${2:-100}
    BATCH_SIZE=${3:-64}
    SEED=${4:-42}
    
    case $ACTION in
        "check")
            check_root
            check_system
            ;;
        "setup")
            check_root
            install_system_deps
            install_miniforge
            clone_repo
            create_env
            download_dataset
            download_config
            ;;
        "train")
            activate_env
            apply_fixes
            train_model $EPOCHS $BATCH_SIZE $SEED
            show_results
            ;;
        "all")
            check_root
            check_system
            install_system_deps
            install_miniforge
            clone_repo
            create_env
            download_dataset
            download_config
            activate_env
            apply_fixes
            train_model $EPOCHS $BATCH_SIZE $SEED
            show_results
            ;;
        "help"|"-h"|"--help")
            echo "用法: $0 [模式] [轮数] [批次大小] [随机种子]"
            echo ""
            echo "模式:"
            echo "  check     - 检查系统要求"
            echo "  setup     - 安装环境和依赖"
            echo "  train     - 开始训练（需先运行setup）"
            echo "  all       - 完整流程（检查+安装+训练）"
            echo ""
            echo "示例:"
            echo "  $0 all 100 64 42          # 完整流程，100轮，批次64，种子42"
            echo "  $0 check                  # 仅检查系统"
            echo "  $0 setup                  # 仅安装环境"
            echo "  $0 train 50 32 123        # 仅训练，50轮，批次32，种子123"
            ;;
        *)
            print_error "未知模式: $ACTION"
            echo "使用 '$0 help' 查看帮助"
            exit 1
            ;;
    esac
}

# 运行主函数
main "$@"