#!/usr/bin/env python3
"""
================================================================================
Steps 与 CFG 对比实验 (vLLM-Omni 框架)
================================================================================

Baseline 配置:
- 取样数 (benchmark_runs): 1
- Seed: 1
- 模型: Qwen/Qwen-Image-Edit-2511
- 精度: bfloat16 (BF16)
- FA3: 开 (FLASH_ATTN)
- Guidance Scale: 1.0

对比配置矩阵:
- Steps: 4, 10, 20, 40
- CFG: 1, 2, 4, 6

共 16 种配置:
| Steps | CFG=1 | CFG=2 | CFG=4 | CFG=6 |
|-------|-------|-------|-------|-------|
| 4     | ✓     | ✓     | ✓     | ✓     |
| 10    | ✓     | ✓     | ✓     | ✓     |
| 20    | ✓     | ✓     | ✓     | ✓     |
| 40    | ✓     | ✓     | ✓     | ✓     |

框架: vLLM-Omni v0.14.0+
GPU: NVIDIA H100 NVL
================================================================================
"""

import os
import sys
import time
import json
import logging
import gc
import subprocess
import platform
import argparse
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
from pathlib import Path
from enum import Enum

import torch
import numpy as np
import pandas as pd
from PIL import Image

# ================================================================================
# Baseline 配置常量
# ================================================================================

BASELINE_CONFIG = {
    "model_id": "Qwen/Qwen-Image-Edit-2511",
    "seed": 1,
    "benchmark_runs": 1,
    "warmup_runs": 1,
    "precision": "bfloat16",  # BF16
    "fa3_enabled": True,       # FA3 ON
    "attention_backend": "FLASH_ATTN",
    "guidance_scale": 1.0,
}

# 实验变量
STEPS_VALUES = [4, 10, 20, 40]
CFG_VALUES = [1, 2, 4, 6]

# ================================================================================
# 环境配置
# ================================================================================

# 使用 NVMe 磁盘存储 HuggingFace 缓存 (3.5T 空间)
os.environ['HF_HOME'] = '/nvme/huggingface_cache'

# 项目路径
PROJECT_ROOT_PATH = Path(__file__).parent.parent
MODEL_IMAGES_DIR = PROJECT_ROOT_PATH / "virtual_tryon_pictures" / "photos" / "models"
CLOTHES_IMAGES_DIR = PROJECT_ROOT_PATH / "virtual_tryon_pictures" / "photos" / "clothes" / "upper_body"

# 固定测试图片
FIXED_MODEL_IMAGE = "model_1_17532573963501941425"
FIXED_CLOTHES_IMAGE = "upper_body_1"

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ================================================================================
# 数据类
# ================================================================================

@dataclass
class ExperimentConfig:
    """实验配置"""
    # 模型配置
    model_id: str = BASELINE_CONFIG["model_id"]
    precision: str = BASELINE_CONFIG["precision"]
    
    # FA3 配置 (固定)
    fa3_enabled: bool = BASELINE_CONFIG["fa3_enabled"]
    attention_backend: str = BASELINE_CONFIG["attention_backend"]
    
    # 推理配置 (变量)
    num_inference_steps: int = 40
    true_cfg_scale: float = 4.0
    guidance_scale: float = BASELINE_CONFIG["guidance_scale"]
    seed: int = BASELINE_CONFIG["seed"]
    
    # 基准测试配置
    warmup_runs: int = BASELINE_CONFIG["warmup_runs"]
    benchmark_runs: int = BASELINE_CONFIG["benchmark_runs"]
    
    # 图片配置
    model_image: str = FIXED_MODEL_IMAGE
    clothes_image: str = FIXED_CLOTHES_IMAGE
    
    def get_config_name(self) -> str:
        """生成配置名称"""
        return f"Steps{self.num_inference_steps}_CFG{int(self.true_cfg_scale)}"
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "model_id": self.model_id,
            "precision": self.precision,
            "fa3_enabled": self.fa3_enabled,
            "attention_backend": self.attention_backend,
            "num_inference_steps": self.num_inference_steps,
            "true_cfg_scale": self.true_cfg_scale,
            "guidance_scale": self.guidance_scale,
            "seed": self.seed,
            "warmup_runs": self.warmup_runs,
            "benchmark_runs": self.benchmark_runs,
            "model_image": self.model_image,
            "clothes_image": self.clothes_image,
            "config_name": self.get_config_name(),
        }


@dataclass
class SystemInfo:
    """系统信息"""
    gpu_name: str = ""
    gpu_memory_total_gb: float = 0.0
    gpu_driver_version: str = ""
    cuda_version: str = ""
    python_version: str = ""
    torch_version: str = ""
    vllm_omni_version: str = ""
    flash_attn_version: str = ""
    os_info: str = ""
    hostname: str = ""
    
    @classmethod
    def collect(cls) -> "SystemInfo":
        """收集系统信息"""
        info = cls()
        
        if torch.cuda.is_available():
            info.gpu_name = torch.cuda.get_device_name(0)
            info.gpu_memory_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            info.cuda_version = torch.version.cuda or "Unknown"
            
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], 
                                       capture_output=True, text=True)
                info.gpu_driver_version = result.stdout.strip()
            except:
                info.gpu_driver_version = "Unknown"
        
        info.python_version = sys.version.split()[0]
        info.torch_version = torch.__version__
        
        try:
            import vllm_omni
            info.vllm_omni_version = getattr(vllm_omni, '__version__', 'Unknown')
        except:
            info.vllm_omni_version = "Unknown"
        
        try:
            import flash_attn
            info.flash_attn_version = flash_attn.__version__
        except:
            info.flash_attn_version = "Not installed (using vLLM-Omni built-in)"
        
        info.os_info = f"{platform.system()} {platform.release()}"
        info.hostname = platform.node()
        
        return info
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass 
class ExperimentResult:
    """实验结果"""
    config_name: str
    num_steps: int
    cfg_scale: float
    
    # 固定配置
    precision: str
    fa3_enabled: bool
    
    # 性能指标
    latency_ms: float
    throughput_img_per_sec: float
    
    # 内存指标
    peak_memory_gb: float
    
    # 相对性能
    speedup_vs_baseline: float = 1.0
    
    # 输出
    output_image_path: str = ""
    
    # 元数据
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return asdict(self)


# ================================================================================
# 主实验类
# ================================================================================

class StepsCFGBaselineExperiment:
    """Steps 与 CFG 对比实验"""
    
    def __init__(self):
        self.results: List[ExperimentResult] = []
        self.baseline_latency: Optional[float] = None
        
        # 收集系统信息
        self.system_info = SystemInfo.collect()
        
        # 输出目录
        self.output_dir = Path(__file__).parent / "results" / "steps_cfg_baseline"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_output_dir = self.output_dir / "output_images"
        self.images_output_dir.mkdir(exist_ok=True)
        
        # 虚拟换装提示词
        self.tryon_prompt = "让图2中的模特穿上图1中的衣服，保持模特的脸部、姿势和背景不变。"
        
        # 负面提示词 (用于 CFG 生效 - 必须提供才能使 true_cfg_scale > 1 生效)
        # 注意: 只要不是 None 就可以使 CFG 生效，保持与客户设置一致
        self.negative_prompt = " "
        
        # 实验配置列表
        self.experiment_configs: List[ExperimentConfig] = []
        
        # Omni 模型 (复用)
        self.omni = None
        
    def print_banner(self):
        """打印实验横幅"""
        banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║               Steps 与 CFG 对比实验 (vLLM-Omni)                              ║
║               Steps & CFG Benchmark Experiment                               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
        print(banner)
        
    def print_baseline_config(self):
        """打印 Baseline 配置"""
        print("\n" + "=" * 80)
        print("📋 BASELINE 配置 (固定参数)")
        print("=" * 80)
        print(f"  模型 (Model):           {BASELINE_CONFIG['model_id']}")
        print(f"  随机种子 (Seed):        {BASELINE_CONFIG['seed']}")
        print(f"  取样数 (Benchmark):     {BASELINE_CONFIG['benchmark_runs']}")
        print(f"  预热轮数 (Warmup):      {BASELINE_CONFIG['warmup_runs']}")
        print(f"  精度 (Precision):       {BASELINE_CONFIG['precision']} (BF16)")
        print(f"  FA3:                    {'开 (FLASH_ATTN)' if BASELINE_CONFIG['fa3_enabled'] else '关 (TORCH_SDPA)'}")
        print(f"  Guidance Scale:         {BASELINE_CONFIG['guidance_scale']}")
        print("=" * 80)
        
        print("\n📊 实验变量:")
        print(f"  Steps:                  {STEPS_VALUES}")
        print(f"  CFG Values:             {CFG_VALUES}")
        print(f"  总配置数:               {len(STEPS_VALUES) * len(CFG_VALUES)} (4x4 矩阵)")
        print("=" * 80)
        
    def print_system_info(self):
        """打印系统信息"""
        info = self.system_info
        print("\n" + "=" * 80)
        print("🖥️  系统环境信息")
        print("=" * 80)
        print(f"  GPU:                {info.gpu_name}")
        print(f"  GPU Memory:         {info.gpu_memory_total_gb:.2f} GB")
        print(f"  GPU Driver:         {info.gpu_driver_version}")
        print(f"  CUDA Version:       {info.cuda_version}")
        print(f"  Python Version:     {info.python_version}")
        print(f"  PyTorch Version:    {info.torch_version}")
        print(f"  vLLM-Omni Version:  {info.vllm_omni_version}")
        print(f"  FlashAttention:     {info.flash_attn_version}")
        print(f"  OS:                 {info.os_info}")
        print(f"  Hostname:           {info.hostname}")
        print("=" * 80)
        
    def setup_experiment_configs(self):
        """设置实验配置矩阵: Steps x CFG"""
        
        # 生成 16 种配置组合 (4 steps x 4 cfg)
        for steps in STEPS_VALUES:
            for cfg in CFG_VALUES:
                config = ExperimentConfig(
                    num_inference_steps=steps,
                    true_cfg_scale=float(cfg),
                )
                self.experiment_configs.append(config)
        
        # 打印实验配置矩阵
        print("\n" + "=" * 80)
        print("🔬 实验配置矩阵 (4x4 = 16 种配置)")
        print("=" * 80)
        print()
        print("              │   CFG=1    │   CFG=2    │   CFG=4    │   CFG=6    │")
        print("  ────────────┼────────────┼────────────┼────────────┼────────────┤")
        print("   Steps=4    │   配置 1   │   配置 2   │   配置 3   │   配置 4   │")
        print("  ────────────┼────────────┼────────────┼────────────┼────────────┤")
        print("   Steps=10   │   配置 5   │   配置 6   │   配置 7   │   配置 8   │")
        print("  ────────────┼────────────┼────────────┼────────────┼────────────┤")
        print("   Steps=20   │   配置 9   │   配置10   │   配置11   │   配置12   │")
        print("  ────────────┼────────────┼────────────┼────────────┼────────────┤")
        print("   Steps=40   │   配置13   │   配置14   │   配置15   │   配置16   │")
        print("  ────────────┴────────────┴────────────┴────────────┴────────────┘")
        print()
        
        print("  详细配置列表:")
        print("  " + "-" * 60)
        for i, config in enumerate(self.experiment_configs, 1):
            print(f"    配置 {i:2d}: {config.get_config_name()}")
        print("=" * 80)
        
    def load_images(self) -> Tuple[Image.Image, Image.Image]:
        """加载测试图片"""
        
        model_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.webp']:
            path = MODEL_IMAGES_DIR / f"{FIXED_MODEL_IMAGE}{ext}"
            if path.exists():
                model_path = path
                break
        
        clothes_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.webp']:
            path = CLOTHES_IMAGES_DIR / f"{FIXED_CLOTHES_IMAGE}{ext}"
            if path.exists():
                clothes_path = path
                break
        
        if not model_path:
            raise FileNotFoundError(f"Model image not found: {FIXED_MODEL_IMAGE}")
        if not clothes_path:
            raise FileNotFoundError(f"Clothes image not found: {FIXED_CLOTHES_IMAGE}")
        
        model_image = Image.open(model_path).convert('RGB')
        clothes_image = Image.open(clothes_path).convert('RGB')
        
        logger.info(f"Loaded model image: {model_path} (size: {model_image.size})")
        logger.info(f"Loaded clothes image: {clothes_path} (size: {clothes_image.size})")
        
        return clothes_image, model_image
    
    def load_model(self):
        """加载模型 (一次加载，复用)"""
        
        if self.omni is not None:
            return
        
        # 设置 FA3 环境变量
        os.environ['DIFFUSION_ATTENTION_BACKEND'] = BASELINE_CONFIG["attention_backend"]
        logger.info(f"Setting DIFFUSION_ATTENTION_BACKEND={BASELINE_CONFIG['attention_backend']}")
        
        # 导入 vLLM-Omni
        try:
            from vllm_omni.entrypoints.omni import Omni
            logger.info("vLLM-Omni imported successfully")
        except ImportError as e:
            logger.error(f"Failed to import vllm_omni: {e}")
            raise
        
        # 加载模型
        logger.info(f"Loading model: {BASELINE_CONFIG['model_id']}")
        logger.info(f"Precision: {BASELINE_CONFIG['precision']}")
        logger.info(f"FA3 Enabled: {BASELINE_CONFIG['fa3_enabled']}")
        
        model_kwargs = {
            "model": BASELINE_CONFIG['model_id'],
            "dtype": BASELINE_CONFIG['precision'],
        }
        
        try:
            self.omni = Omni(**model_kwargs)
            logger.info("Model loaded successfully")
        except TypeError as e:
            logger.warning(f"dtype parameter not supported: {e}, using model default")
            self.omni = Omni(model=BASELINE_CONFIG['model_id'])
    
    def run_single_config(self, config: ExperimentConfig, config_idx: int,
                          clothes_image: Image.Image, model_image: Image.Image) -> ExperimentResult:
        """运行单个配置的实验"""
        
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        
        config_name = config.get_config_name()
        
        # 检查 CFG 是否会生效 (需要 true_cfg_scale > 1 且有 negative_prompt)
        cfg_active = config.true_cfg_scale > 1 and self.negative_prompt is not None
        
        print("\n" + "=" * 80)
        print(f"▶ 运行配置 {config_idx}: {config_name}")
        print("=" * 80)
        print(f"  Inference Steps:        {config.num_inference_steps}")
        print(f"  True CFG Scale:         {config.true_cfg_scale}")
        print(f"  CFG Active:             {'✓ YES (negative_prompt provided)' if cfg_active else '✗ NO (CFG=1 or no negative_prompt)'}")
        print(f"  Guidance Scale:         {config.guidance_scale}")
        print(f"  Seed:                   {config.seed}")
        print(f"  精度 (Precision):       {config.precision} (BF16)")
        print(f"  FA3:                    {'ON' if config.fa3_enabled else 'OFF'}")
        print("=" * 80)
        
        # 清理 GPU 缓存 (但保留模型)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # 创建 generator
        generator = torch.Generator(device='cuda').manual_seed(config.seed)
        
        # Warmup
        print(f"\n[Warmup] 运行 {config.warmup_runs} 次预热...")
        for i in range(config.warmup_runs):
            warmup_start = time.time()
            _ = self.omni.generate(
                {
                    "prompt": self.tryon_prompt,
                    "negative_prompt": self.negative_prompt,  # 必须提供才能使 CFG 生效
                    "multi_modal_data": {"image": [clothes_image, model_image]},
                },
                OmniDiffusionSamplingParams(
                    generator=generator,
                    true_cfg_scale=config.true_cfg_scale,
                    guidance_scale=config.guidance_scale,
                    num_inference_steps=config.num_inference_steps,
                ),
            )
            warmup_time = (time.time() - warmup_start) * 1000
            print(f"  Warmup {i+1}: {warmup_time:.2f} ms")
        
        # Benchmark (单次取样)
        print(f"\n[Benchmark] 运行 {config.benchmark_runs} 次基准测试...")
        
        # Reset generator for consistent results
        generator = torch.Generator(device='cuda').manual_seed(config.seed)
        
        torch.cuda.synchronize()
        start_time = time.time()
        
        outputs = self.omni.generate(
            {
                "prompt": self.tryon_prompt,
                "negative_prompt": self.negative_prompt,  # 必须提供才能使 CFG 生效
                "multi_modal_data": {"image": [clothes_image, model_image]},
            },
            OmniDiffusionSamplingParams(
                generator=generator,
                true_cfg_scale=config.true_cfg_scale,
                guidance_scale=config.guidance_scale,
                num_inference_steps=config.num_inference_steps,
            ),
        )
        
        torch.cuda.synchronize()
        latency = (time.time() - start_time) * 1000
        
        print(f"  Run 1: {latency:.2f} ms")
        
        # 获取输出图片
        output_image = None
        first_output = outputs[0]
        if hasattr(first_output, "request_output") and first_output.request_output:
            output_image = first_output.request_output[0].images[0]
        
        # 统计
        throughput = 1000.0 / latency
        peak_memory = torch.cuda.max_memory_allocated() / (1024**3)
        
        # 计算加速比 (第一个配置为基准)
        speedup = 1.0
        if self.baseline_latency is not None:
            speedup = self.baseline_latency / latency
        else:
            self.baseline_latency = latency
        
        # 保存输出图片
        output_path = self.images_output_dir / f"{config_name}.png"
        if output_image:
            output_image.save(output_path)
            logger.info(f"Saved output image: {output_path}")
        
        # 创建结果
        result = ExperimentResult(
            config_name=config_name,
            num_steps=config.num_inference_steps,
            cfg_scale=config.true_cfg_scale,
            precision=config.precision,
            fa3_enabled=config.fa3_enabled,
            latency_ms=latency,
            throughput_img_per_sec=throughput,
            peak_memory_gb=peak_memory,
            speedup_vs_baseline=speedup,
            output_image_path=str(output_path),
        )
        
        self.results.append(result)
        
        # 打印结果摘要
        print("\n" + "-" * 60)
        print(f"📊 配置 {config_name} 结果:")
        print("-" * 60)
        print(f"  延迟 (Latency):          {latency:.2f} ms")
        print(f"  吞吐量 (Throughput):     {throughput:.4f} img/s")
        print(f"  峰值内存 (Peak Memory):  {peak_memory:.2f} GB")
        print(f"  相对基准加速比:          {speedup:.2f}x")
        print("-" * 60)
        
        return result
    
    def run_all_experiments(self):
        """运行所有实验"""
        
        self.print_banner()
        self.print_baseline_config()
        self.print_system_info()
        self.setup_experiment_configs()
        
        print("\n" + "=" * 80)
        print("🚀 开始运行实验")
        print("=" * 80)
        
        # 加载模型 (一次加载)
        print("\n[Model Loading] 加载模型...")
        self.load_model()
        
        # 加载图片
        clothes_image, model_image = self.load_images()
        
        total_configs = len(self.experiment_configs)
        
        for i, config in enumerate(self.experiment_configs, 1):
            print(f"\n>>> 进度: {i}/{total_configs}")
            try:
                self.run_single_config(config, i, clothes_image, model_image)
            except Exception as e:
                logger.error(f"Failed to run config {config.get_config_name()}: {e}")
                import traceback
                traceback.print_exc()
        
        # 清理模型
        del self.omni
        self.omni = None
        gc.collect()
        torch.cuda.empty_cache()
        
        # 保存结果
        self.save_results()
        
        # 生成报告
        self.generate_report()
        
    def save_results(self):
        """保存实验结果"""
        
        # 保存 JSON
        json_path = self.output_dir / "steps_cfg_results.json"
        results_data = {
            "baseline_config": BASELINE_CONFIG,
            "experiment_variables": {
                "steps_values": STEPS_VALUES,
                "cfg_values": CFG_VALUES,
            },
            "system_info": self.system_info.to_dict(),
            "experiment_configs": [c.to_dict() for c in self.experiment_configs],
            "results": [r.to_dict() for r in self.results],
            "timestamp": datetime.now().isoformat(),
        }
        with open(json_path, 'w') as f:
            json.dump(results_data, f, indent=2, default=str)
        logger.info(f"Saved JSON results to {json_path}")
        
        # 保存 CSV
        csv_path = self.output_dir / "steps_cfg_results.csv"
        df = pd.DataFrame([r.to_dict() for r in self.results])
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved CSV results to {csv_path}")
    
    def generate_report(self):
        """生成实验报告"""
        
        report_path = self.output_dir / "steps_cfg_report.txt"
        
        with open(report_path, 'w') as f:
            # 报告头
            f.write("=" * 80 + "\n")
            f.write("Steps 与 CFG 对比实验报告\n")
            f.write("Steps & CFG Benchmark Report\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"报告生成时间: {datetime.now().isoformat()}\n\n")
            
            # Baseline 配置
            f.write("-" * 80 + "\n")
            f.write("1. Baseline 配置 (固定参数)\n")
            f.write("-" * 80 + "\n")
            f.write(f"  模型 (Model):           {BASELINE_CONFIG['model_id']}\n")
            f.write(f"  随机种子 (Seed):        {BASELINE_CONFIG['seed']}\n")
            f.write(f"  取样数 (Benchmark):     {BASELINE_CONFIG['benchmark_runs']}\n")
            f.write(f"  精度 (Precision):       {BASELINE_CONFIG['precision']} (BF16)\n")
            f.write(f"  FA3:                    {'开 (FLASH_ATTN)' if BASELINE_CONFIG['fa3_enabled'] else '关 (TORCH_SDPA)'}\n")
            f.write(f"  Guidance Scale:         {BASELINE_CONFIG['guidance_scale']}\n\n")
            
            f.write("  实验变量:\n")
            f.write(f"    Steps:                {STEPS_VALUES}\n")
            f.write(f"    CFG Values:           {CFG_VALUES}\n")
            f.write(f"    总配置数:             {len(STEPS_VALUES) * len(CFG_VALUES)}\n\n")
            
            # 系统信息
            f.write("-" * 80 + "\n")
            f.write("2. 系统环境信息\n")
            f.write("-" * 80 + "\n")
            info = self.system_info
            f.write(f"  GPU:                {info.gpu_name}\n")
            f.write(f"  GPU Memory:         {info.gpu_memory_total_gb:.2f} GB\n")
            f.write(f"  CUDA Version:       {info.cuda_version}\n")
            f.write(f"  PyTorch Version:    {info.torch_version}\n")
            f.write(f"  vLLM-Omni Version:  {info.vllm_omni_version}\n\n")
            
            # 实验配置矩阵
            f.write("-" * 80 + "\n")
            f.write("3. 实验配置矩阵 (Steps x CFG)\n")
            f.write("-" * 80 + "\n\n")
            f.write("              │   CFG=1    │   CFG=2    │   CFG=4    │   CFG=6    │\n")
            f.write("  ────────────┼────────────┼────────────┼────────────┼────────────┤\n")
            f.write("   Steps=4    │   配置 1   │   配置 2   │   配置 3   │   配置 4   │\n")
            f.write("  ────────────┼────────────┼────────────┼────────────┼────────────┤\n")
            f.write("   Steps=10   │   配置 5   │   配置 6   │   配置 7   │   配置 8   │\n")
            f.write("  ────────────┼────────────┼────────────┼────────────┼────────────┤\n")
            f.write("   Steps=20   │   配置 9   │   配置10   │   配置11   │   配置12   │\n")
            f.write("  ────────────┼────────────┼────────────┼────────────┼────────────┤\n")
            f.write("   Steps=40   │   配置13   │   配置14   │   配置15   │   配置16   │\n")
            f.write("  ────────────┴────────────┴────────────┴────────────┴────────────┘\n\n")
            
            # 结果表格
            f.write("-" * 80 + "\n")
            f.write("4. 实验结果\n")
            f.write("-" * 80 + "\n\n")
            
            headers = ["Config", "Steps", "CFG", "Latency(ms)", "Throughput", "Memory(GB)", "Speedup"]
            col_widths = [18, 7, 6, 14, 12, 11, 9]
            
            header_line = "|"
            for header, width in zip(headers, col_widths):
                header_line += f" {header:^{width}} |"
            f.write(header_line + "\n")
            
            separator = "|" + "|".join(["-" * (w + 2) for w in col_widths]) + "|"
            f.write(separator + "\n")
            
            for result in self.results:
                row = "|"
                row += f" {result.config_name:<{col_widths[0]}} |"
                row += f" {result.num_steps:^{col_widths[1]}} |"
                row += f" {int(result.cfg_scale):^{col_widths[2]}} |"
                row += f" {result.latency_ms:>{col_widths[3]-1}.2f} |"
                row += f" {result.throughput_img_per_sec:>{col_widths[4]-1}.4f} |"
                row += f" {result.peak_memory_gb:>{col_widths[5]-1}.2f} |"
                row += f" {result.speedup_vs_baseline:>{col_widths[6]-1}.2f}x |"
                f.write(row + "\n")
            
            f.write("\n")
            
            # Steps 分析
            f.write("-" * 80 + "\n")
            f.write("5. Steps 影响分析 (按 CFG 分组)\n")
            f.write("-" * 80 + "\n\n")
            
            for cfg in CFG_VALUES:
                cfg_results = [r for r in self.results if int(r.cfg_scale) == cfg]
                if cfg_results:
                    f.write(f"  CFG={cfg}:\n")
                    for r in cfg_results:
                        f.write(f"    Steps={r.num_steps:2d}: {r.latency_ms:8.2f} ms\n")
                    
                    # 延迟与 Steps 的关系
                    min_result = min(cfg_results, key=lambda r: r.latency_ms)
                    max_result = max(cfg_results, key=lambda r: r.latency_ms)
                    f.write(f"    最快: Steps={min_result.num_steps} ({min_result.latency_ms:.2f} ms)\n")
                    f.write(f"    最慢: Steps={max_result.num_steps} ({max_result.latency_ms:.2f} ms)\n")
                    f.write(f"    延迟比: {max_result.latency_ms / min_result.latency_ms:.2f}x\n\n")
            
            # CFG 分析
            f.write("-" * 80 + "\n")
            f.write("6. CFG 影响分析 (按 Steps 分组)\n")
            f.write("-" * 80 + "\n\n")
            
            for steps in STEPS_VALUES:
                steps_results = [r for r in self.results if r.num_steps == steps]
                if steps_results:
                    f.write(f"  Steps={steps}:\n")
                    for r in steps_results:
                        f.write(f"    CFG={int(r.cfg_scale)}: {r.latency_ms:8.2f} ms\n")
                    
                    min_result = min(steps_results, key=lambda r: r.latency_ms)
                    max_result = max(steps_results, key=lambda r: r.latency_ms)
                    f.write(f"    最快: CFG={int(min_result.cfg_scale)} ({min_result.latency_ms:.2f} ms)\n")
                    f.write(f"    最慢: CFG={int(max_result.cfg_scale)} ({max_result.latency_ms:.2f} ms)\n")
                    f.write(f"    延迟比: {max_result.latency_ms / min_result.latency_ms:.2f}x\n\n")
            
            # 延迟矩阵
            f.write("-" * 80 + "\n")
            f.write("7. 延迟矩阵 (ms)\n")
            f.write("-" * 80 + "\n\n")
            
            # Create latency matrix
            f.write("              │")
            for cfg in CFG_VALUES:
                f.write(f"   CFG={cfg:d}   │")
            f.write("\n")
            f.write("  ────────────┼" + "────────────┼" * len(CFG_VALUES) + "\n")
            
            for steps in STEPS_VALUES:
                f.write(f"   Steps={steps:2d}  │")
                for cfg in CFG_VALUES:
                    result = next((r for r in self.results if r.num_steps == steps and int(r.cfg_scale) == cfg), None)
                    if result:
                        f.write(f" {result.latency_ms:8.2f}  │")
                    else:
                        f.write(f"   N/A     │")
                f.write("\n")
            
            f.write("\n")
            
            # 结论
            f.write("-" * 80 + "\n")
            f.write("8. 结论与建议\n")
            f.write("-" * 80 + "\n\n")
            
            if self.results:
                best_result = min(self.results, key=lambda r: r.latency_ms)
                worst_result = max(self.results, key=lambda r: r.latency_ms)
                
                f.write(f"  最快配置: {best_result.config_name}\n")
                f.write(f"    Steps={best_result.num_steps}, CFG={int(best_result.cfg_scale)}\n")
                f.write(f"    延迟: {best_result.latency_ms:.2f} ms\n")
                f.write(f"    吞吐量: {best_result.throughput_img_per_sec:.4f} img/s\n\n")
                
                f.write(f"  最慢配置: {worst_result.config_name}\n")
                f.write(f"    Steps={worst_result.num_steps}, CFG={int(worst_result.cfg_scale)}\n")
                f.write(f"    延迟: {worst_result.latency_ms:.2f} ms\n\n")
                
                speedup_ratio = worst_result.latency_ms / best_result.latency_ms
                f.write(f"  总体加速比: {speedup_ratio:.2f}x\n\n")
                
                f.write("  建议:\n")
                f.write("    - 较低 Steps (4) 可大幅降低延迟，但需权衡图像质量\n")
                f.write("    - CFG 对延迟影响较小，可根据质量需求调整\n")
                f.write("    - 生产环境推荐: 根据质量与延迟需求选择合适配置\n")
                f.write("    - 快速预览: Steps=4, CFG=2-4\n")
                f.write("    - 高质量输出: Steps=20-40, CFG=4-6\n")
            
            f.write("\n" + "=" * 80 + "\n")
        
        logger.info(f"Saved report to {report_path}")
        
        # 打印结果摘要到控制台
        self.print_summary()
    
    def print_summary(self):
        """打印结果摘要"""
        
        print("\n" + "=" * 80)
        print("📊 实验结果摘要")
        print("=" * 80)
        
        # 创建结果表格
        if self.results:
            print()
            print(f"{'Config':<18} {'Steps':<7} {'CFG':<6} {'Latency(ms)':<14} {'Throughput':<12} {'Memory(GB)':<11} {'Speedup':<9}")
            print("-" * 80)
            
            for r in self.results:
                print(f"{r.config_name:<18} {r.num_steps:<7} {int(r.cfg_scale):<6} {r.latency_ms:<14.2f} {r.throughput_img_per_sec:<12.4f} {r.peak_memory_gb:<11.2f} {r.speedup_vs_baseline:.2f}x")
            
            print("=" * 80)
            
            # 延迟矩阵表
            print("\n📊 延迟矩阵 (ms):")
            print()
            print(f"{'':12}│{'CFG=1':^12}│{'CFG=2':^12}│{'CFG=4':^12}│{'CFG=6':^12}│")
            print("────────────┼" + "────────────┼" * 4)
            
            for steps in STEPS_VALUES:
                row = f"  Steps={steps:2d}  │"
                for cfg in CFG_VALUES:
                    result = next((r for r in self.results if r.num_steps == steps and int(r.cfg_scale) == cfg), None)
                    if result:
                        row += f" {result.latency_ms:8.2f}  │"
                    else:
                        row += f"   N/A     │"
                print(row)
            
            # 最佳配置
            best = min(self.results, key=lambda r: r.latency_ms)
            worst = max(self.results, key=lambda r: r.latency_ms)
            print()
            print(f"🏆 最快配置: {best.config_name} (Steps={best.num_steps}, CFG={int(best.cfg_scale)}) - {best.latency_ms:.2f} ms")
            print(f"🐢 最慢配置: {worst.config_name} (Steps={worst.num_steps}, CFG={int(worst.cfg_scale)}) - {worst.latency_ms:.2f} ms")
            print(f"⚡ 加速比: {worst.latency_ms / best.latency_ms:.2f}x")
        
        print("\n" + "=" * 80)
        print("📁 输出文件:")
        print(f"  报告: {self.output_dir / 'steps_cfg_report.txt'}")
        print(f"  JSON: {self.output_dir / 'steps_cfg_results.json'}")
        print(f"  CSV:  {self.output_dir / 'steps_cfg_results.csv'}")
        print(f"  图片: {self.images_output_dir}")
        print("=" * 80)


def main():
    """主函数"""
    experiment = StepsCFGBaselineExperiment()
    experiment.run_all_experiments()


if __name__ == '__main__':
    main()
