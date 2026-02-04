# Qwen-Image-Edit 推理优化实验框架

基于 Azure H100 GPU 的 Qwen-Image-Edit-2511 模型推理性能对比实验框架，支持精度、FlashAttention、Cache 策略、CFG 参数等多维度优化对比。

## 目录

- [项目概述](#项目概述)
- [环境搭建](#环境搭建)
- [项目结构](#项目结构)
- [实验说明](#实验说明)
- [快速开始](#快速开始)
- [统一输出规范](#统一输出规范)
- [配置说明](#配置说明)

---

## 项目概述

本框架针对 Qwen-Image-Edit-2511 模型设计了四组对比实验，用于评估不同推理优化策略对性能和图像质量的影响：

| 实验 | 目标 | 核心变量 |
|------|------|----------|
| **Precision/FA3** | 评估精度与 FlashAttention 对推理的影响 | BF16/FP8 × FA3 开关 |
| **Cache** | 对比不同推理步数的效率 | 步数 10/20/30/40/50 |
| **Ulysses** | 评估序列并行策略的扩展性 | 并行度 1/2/4/8 |
| **CFG** | 分析 CFG 参数与步数的速度-质量权衡 | 4/10/20/40 步 × CFG 2/4/6 |

所有实验均使用固定测试图片（模特1 + 上衣1），与 40/80/100 步 baseline 进行质量对比。

---

## 环境搭建

### 硬件要求

| 组件 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | NVIDIA A100 80GB | NVIDIA H100 80GB+ |
| 显存 | ≥80GB | ≥94GB (H100 NVL) |
| 内存 | ≥64GB | ≥128GB |
| 磁盘 | ≥200GB | ≥500GB NVMe |

### 方式：Azure ML 虚拟机（推荐）

使用 Azure 提供的预装 ML 环境最为简便：

```bash
# 1. 创建 Azure VM (推荐 Standard_NC40ads_H100_v5 或类似配置)
#    选择 Ubuntu 22.04 + NVIDIA GPU 驱动预装镜像

# 2. SSH 连接到 VM
ssh azureuser@<your-vm-ip>

# 3. 激活预装的 conda 环境
conda activate azureml_py38  # 或其他预装环境

# 4. 安装额外依赖
pip install diffusers transformers accelerate safetensors
pip install lpips scikit-image  # 图像质量评估
pip install flash-attn --no-build-isolation  # FlashAttention (可选)

# 5. 设置模型缓存目录（使用大容量 NVMe 磁盘）
export HF_HOME=/data/huggingface_cache
mkdir -p $HF_HOME

# 6. 克隆项目
git clone <your-repo-url> ~/AI_Dressing
cd ~/AI_Dressing/experiments
```


### 模型下载

模型会在首次运行时自动下载，也可提前下载：

```bash
# 设置 HuggingFace Token（如果模型需要授权）
huggingface-cli login

# 预下载模型（约 54GB）
python -c "
from diffusers import QwenImageEditPlusPipeline
import torch
pipe = QwenImageEditPlusPipeline.from_pretrained(
    'Qwen/Qwen-Image-Edit-2511',
    torch_dtype=torch.bfloat16
)
print('Model downloaded successfully!')
"
```

### 验证环境

```bash
cd experiments
python test_qwen_image_edit.py
```

成功输出应包含：
- GPU 检测通过 (H100/A100)
- PyTorch + CUDA 正常
- Diffusers 加载成功
- 测试推理完成

---

## 项目结构

```
experiments/
├── config/
│   └── experiment_config.yaml      # 实验参数配置
├── utils/
│   ├── __init__.py
│   ├── experiment_base.py          # 统一数据类、图片加载/保存、报表生成
│   └── image_quality.py            # 图像质量评估 (SSIM/LPIPS/Inception)
├── results/                        # 实验输出目录
│   ├── precision_fa3/
│   ├── cache/
│   ├── ulysses/
│   └── cfg/
├── run_precision_fa3_experiment.py # 实验1: 精度与 FlashAttention
├── run_cache_experiment.py         # 实验2: 推理步数对比
├── run_ulysses_experiment.py       # 实验3: Ulysses 并行度评估
├── run_cfg_experiment.py           # 实验4: CFG 参数扫描
├── run_all_experiments.py          # 批量运行入口
├── generate_baseline_images.py     # 生成 baseline 图片
├── generate_report.py              # 综合报告生成
├── test_qwen_image_edit.py         # 模型验证脚本
├── requirements.txt                # Python 依赖
└── README.md

virtual_tryon_pictures/
└── photos/
    ├── models/                     # 模特图片
    ├── clothes/upper_body/         # 服装图片
    └── baseline/                   # Baseline 对比图片 (40/80/100/200步)
```

---

## 实验说明

### 统一实验设计

所有实验采用统一的设计：

- **固定测试图片**: 模特1 (`model_1_*`) + 上衣1 (`upper_body_1`)
- **Baseline 对比**: 与 40/80/100 步生成的 baseline 图片比较
- **质量指标**: SSIM (↑更好)、LPIPS (↓更好)、Inception Distance (↓更好)
- **性能指标**: 延迟 (ms)、吞吐量 (img/s)、显存 (GB)

### 各实验配置

| 实验 | 配置矩阵 | 预计耗时 |
|------|----------|----------|
| Precision/FA3 | 2精度 × 2FA配置 = 4组 | ~15分钟 |
| Cache | 6种步数配置 | ~20分钟 |
| Ulysses | 2实测 + 3理论估算 | ~10分钟 |
| CFG | 10种 步数×CFG 组合 | ~30分钟 |

---

## 快速开始

### 1. 生成 Baseline 图片（首次运行）

```bash
python generate_baseline_images.py
```

将在 `virtual_tryon_pictures/photos/baseline/` 生成 40/80/100/200 步的 baseline 图片。

### 2. 运行单个实验

```bash
# 精度/FlashAttention 对比实验
python run_precision_fa3_experiment.py

# Cache 策略对比实验
python run_cache_experiment.py

# Ulysses 并行度评估
python run_ulysses_experiment.py

# CFG 参数扫描
python run_cfg_experiment.py
```

### 3. 批量运行所有实验

```bash
python run_all_experiments.py
```

### 4. 查看结果

```bash
# 结果保存在各实验目录
ls results/precision_fa3/
# precision_fa3_results.csv
# precision_fa3_results.json
# precision_fa3_report.txt
# output_images/
```

---

## 统一输出规范

### 结果目录结构

```
results/{experiment_name}/
├── output_images/                          # 图像输出目录
│   └── {experiment}_{config}_{model}_{clothes}.png
├── {experiment}_results.csv                # CSV 格式结果
├── {experiment}_results.json               # JSON 格式结果
└── {experiment}_recommendations.txt        # 配置建议
```

### 统一结果字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `config_name` | str | 配置名称 |
| `latency_ms` | float | 推理延迟（毫秒） |
| `throughput` | float | 吞吐量（图片/秒） |
| `peak_memory_gb` | float | 显存峰值（GB） |
| `ssim` | float | 结构相似度 (0-1, ↑更好) |
| `lpips` | float | 感知相似度 (↓更好) |
| `inception_dist` | float | Inception 特征距离 (↓更好) |
| `output_image_path` | str | 输出图片路径 |

---

## 配置说明

实验参数定义在 `config/experiment_config.yaml`：

```yaml
global:
  model_name: "Qwen/Qwen-Image-Edit-2511"
  output_dir: "results"
  device: "cuda:0"
  seed: 1
  true_cfg_scale: 4.0
  num_steps: 40

experiment_precision_fa3:
  enabled: true

experiment_cache:
  enabled: true

experiment_ulysses:
  enabled: true

experiment_cfg:
  enabled: true
```

---

## 常见问题

| 问题 | 解决方案 |
|------|----------|
| CUDA OOM | 减小图片尺寸或使用 `enable_model_cpu_offload()` |
| 模型加载失败 | 检查 `HF_HOME` 环境变量和网络连接 |
| FlashAttention 不可用 | 确认 PyTorch ≥2.4 且 CUDA ≥12.1 |
| LPIPS 评估失败 | 安装 `pip install lpips` |
| Baseline 图片不存在 | 运行 `python generate_baseline_images.py` |

---

## 参考资料

- [Qwen-Image-Edit 模型](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- [Diffusers 文档](https://huggingface.co/docs/diffusers)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
