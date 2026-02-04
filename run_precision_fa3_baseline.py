#!/usr/bin/env python3
"""
================================================================================
精度与 FlashAttention-3 对比实验 (vLLM-Omni 框架)
================================================================================

Baseline 配置:
- 取样数 (benchmark_runs): 1
- Seed: 1
- 模型: Qwen/Qwen-Image-Edit-2511
- Steps: 40
- CFG Scale: 4

对比配置矩阵:
- 精度: FP8, BF16
- FA3: 开 (FLASH_ATTN) / 关 (TORCH_SDPA)

共 4 种配置:
1. BF16 + FA3_OFF
2. BF16 + FA3_ON
3. FP8 + FA3_OFF
4. FP8 + FA3_ON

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
    "num_inference_steps": 40,
    "true_cfg_scale": 4.0,
    "guidance_scale": 1.0,
}

# ================================================================================
# 环境配置
# ================================================================================

os.environ['HF_HOME'] = os.environ.get('HF_HOME', '/data/huggingface_cache')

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
# 枚举类型
# ================================================================================

class PrecisionType(Enum):
    """精度类型"""
    BFLOAT16 = "bfloat16"
    FLOAT8 = "float8"  # FP8


class AttentionBackend(Enum):
    """注意力后端"""
    FLASH_ATTN = "FLASH_ATTN"       # FlashAttention-3 (FA3 ON)
    TORCH_SDPA = "TORCH_SDPA"       # PyTorch SDPA (FA3 OFF)


# ================================================================================
# 数据类
# ================================================================================

@dataclass
class ExperimentConfig:
    """实验配置"""
    # 模型配置
    model_id: str = BASELINE_CONFIG["model_id"]
    precision: str = "bfloat16"
    
    # FA3 配置
    fa3_enabled: bool = True
    attention_backend: str = "FLASH_ATTN"
    
    # 推理配置
    num_inference_steps: int = BASELINE_CONFIG["num_inference_steps"]
    true_cfg_scale: float = BASELINE_CONFIG["true_cfg_scale"]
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
        precision_name = "BF16" if self.precision == "bfloat16" else "FP8"
        fa3_status = "FA3_ON" if self.fa3_enabled else "FA3_OFF"
        return f"{precision_name}_{fa3_status}"
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "model_id": self.model_id,
            "precision": self.precision,
            "precision_display": "BF16" if self.precision == "bfloat16" else "FP8",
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
    precision: str
    precision_display: str
    fa3_enabled: bool
    attention_backend: str
    num_steps: int
    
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

class PrecisionFA3BaselineExperiment:
    """精度与 FA3 Baseline 对比实验"""
    
    def __init__(self):
        self.results: List[ExperimentResult] = []
        self.baseline_latency: Optional[float] = None
        
        # 收集系统信息
        self.system_info = SystemInfo.collect()
        
        # 输出目录
        self.output_dir = Path(__file__).parent / "results" / "precision_fa3_baseline"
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
        
    def print_banner(self):
        """打印实验横幅"""
        banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║           精度与 FlashAttention-3 对比实验 (vLLM-Omni)                       ║
║           Precision & FA3 Benchmark Experiment                               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
        print(banner)
        
    def print_baseline_config(self):
        """打印 Baseline 配置"""
        print("\n" + "=" * 80)
        print("📋 BASELINE 配置")
        print("=" * 80)
        print(f"  模型 (Model):           {BASELINE_CONFIG['model_id']}")
        print(f"  随机种子 (Seed):        {BASELINE_CONFIG['seed']}")
        print(f"  取样数 (Benchmark):     {BASELINE_CONFIG['benchmark_runs']}")
        print(f"  预热轮数 (Warmup):      {BASELINE_CONFIG['warmup_runs']}")
        print(f"  推理步数 (Steps):       {BASELINE_CONFIG['num_inference_steps']}")
        print(f"  CFG Scale:              {BASELINE_CONFIG['true_cfg_scale']}")
        print(f"  Guidance Scale:         {BASELINE_CONFIG['guidance_scale']}")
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
        """设置实验配置矩阵: FP8/BF16 x FA3_ON/FA3_OFF"""
        
        # 配置矩阵: 精度 x FA3状态
        precision_configs = [
            ("bfloat16", "BF16"),
            ("float8", "FP8"),
        ]
        
        fa3_configs = [
            (False, AttentionBackend.TORCH_SDPA.value, "FA3_OFF"),
            (True, AttentionBackend.FLASH_ATTN.value, "FA3_ON"),
        ]
        
        # 生成 4 种配置组合
        for precision, precision_name in precision_configs:
            for fa3_enabled, attention_backend, fa3_name in fa3_configs:
                config = ExperimentConfig(
                    precision=precision,
                    fa3_enabled=fa3_enabled,
                    attention_backend=attention_backend,
                )
                self.experiment_configs.append(config)
        
        # 打印实验配置矩阵
        print("\n" + "=" * 80)
        print("🔬 实验配置矩阵 (2x2 = 4 种配置)")
        print("=" * 80)
        print()
        print("                    │     FA3_OFF        │     FA3_ON         │")
        print("                    │   (TORCH_SDPA)     │   (FLASH_ATTN)     │")
        print("  ──────────────────┼────────────────────┼────────────────────┤")
        print("     BF16           │   ✓ 配置 1         │   ✓ 配置 2         │")
        print("  ──────────────────┼────────────────────┼────────────────────┤")
        print("     FP8            │   ✓ 配置 3         │   ✓ 配置 4         │")
        print("  ──────────────────┴────────────────────┴────────────────────┘")
        print()
        
        print("  详细配置列表:")
        print("  " + "-" * 60)
        for i, config in enumerate(self.experiment_configs, 1):
            print(f"    配置 {i}: {config.get_config_name()}")
            print(f"             Precision={config.precision}, FA3={config.fa3_enabled}, Backend={config.attention_backend}")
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
    
    def run_single_config(self, config: ExperimentConfig, config_idx: int) -> ExperimentResult:
        """运行单个配置的实验"""
        
        config_name = config.get_config_name()
        precision_display = "BF16" if config.precision == "bfloat16" else "FP8"
        
        # 设置环境变量
        os.environ['DIFFUSION_ATTENTION_BACKEND'] = config.attention_backend
        
        print("\n" + "=" * 80)
        print(f"▶ 运行配置 {config_idx}: {config_name}")
        print("=" * 80)
        print(f"  精度 (Precision):        {precision_display} ({config.precision})")
        print(f"  FA3 Enabled:            {config.fa3_enabled}")
        print(f"  Attention Backend:      {config.attention_backend}")
        print(f"  Inference Steps:        {config.num_inference_steps}")
        print(f"  CFG Scale:              {config.true_cfg_scale}")
        print(f"  Seed:                   {config.seed}")
        print("=" * 80)
        
        logger.info(f"Setting DIFFUSION_ATTENTION_BACKEND={config.attention_backend}")
        
        # 清理 GPU
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # 导入 vLLM-Omni
        try:
            from vllm_omni.entrypoints.omni import Omni
            from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        except ImportError as e:
            logger.error(f"Failed to import vllm_omni: {e}")
            raise
        
        # 加载图片
        clothes_image, model_image = self.load_images()
        
        # 创建 generator
        generator = torch.Generator(device='cuda').manual_seed(config.seed)
        
        # 加载模型
        logger.info(f"Loading model: {config.model_id}")
        
        # 构建模型参数
        model_kwargs = {"model": config.model_id}
        
        # 设置精度
        if config.precision == "float8":
            model_kwargs["dtype"] = "float8"  # FP8
        else:
            model_kwargs["dtype"] = "bfloat16"  # BF16
        
        try:
            omni = Omni(**model_kwargs)
        except TypeError as e:
            # 如果不支持 dtype 参数，回退到默认
            logger.warning(f"dtype parameter not supported: {e}, using model default")
            omni = Omni(model=config.model_id)
        
        # Warmup
        print(f"\n[Warmup] 运行 {config.warmup_runs} 次预热...")
        for i in range(config.warmup_runs):
            warmup_start = time.time()
            _ = omni.generate(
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
        
        torch.cuda.synchronize()
        start_time = time.time()
        
        outputs = omni.generate(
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
        
        # 计算加速比
        speedup = 1.0
        if self.baseline_latency is not None:
            speedup = self.baseline_latency / latency
        else:
            self.baseline_latency = latency
        
        # 保存输出图片
        output_path = self.images_output_dir / f"{config_name}_{config.num_inference_steps}steps.png"
        if output_image:
            output_image.save(output_path)
            logger.info(f"Saved output image: {output_path}")
        
        # 创建结果
        result = ExperimentResult(
            config_name=config_name,
            precision=config.precision,
            precision_display=precision_display,
            fa3_enabled=config.fa3_enabled,
            attention_backend=config.attention_backend,
            num_steps=config.num_inference_steps,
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
        
        # 清理模型
        del omni
        gc.collect()
        torch.cuda.empty_cache()
        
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
        
        total_configs = len(self.experiment_configs)
        
        for i, config in enumerate(self.experiment_configs, 1):
            print(f"\n>>> 进度: {i}/{total_configs}")
            try:
                self.run_single_config(config, i)
            except Exception as e:
                logger.error(f"Failed to run config {config.get_config_name()}: {e}")
                import traceback
                traceback.print_exc()
        
        # 保存结果
        self.save_results()
        
        # 生成报告
        self.generate_report()
        
    def save_results(self):
        """保存实验结果"""
        
        # 保存 JSON
        json_path = self.output_dir / "baseline_results.json"
        results_data = {
            "baseline_config": BASELINE_CONFIG,
            "system_info": self.system_info.to_dict(),
            "experiment_configs": [c.to_dict() for c in self.experiment_configs],
            "results": [r.to_dict() for r in self.results],
            "timestamp": datetime.now().isoformat(),
        }
        with open(json_path, 'w') as f:
            json.dump(results_data, f, indent=2, default=str)
        logger.info(f"Saved JSON results to {json_path}")
        
        # 保存 CSV
        csv_path = self.output_dir / "baseline_results.csv"
        df = pd.DataFrame([r.to_dict() for r in self.results])
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved CSV results to {csv_path}")
    
    def generate_report(self):
        """生成实验报告"""
        
        report_path = self.output_dir / "baseline_report.txt"
        
        with open(report_path, 'w') as f:
            # 报告头
            f.write("=" * 80 + "\n")
            f.write("精度与 FlashAttention-3 对比实验报告\n")
            f.write("Precision & FA3 Baseline Benchmark Report\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"报告生成时间: {datetime.now().isoformat()}\n\n")
            
            # Baseline 配置
            f.write("-" * 80 + "\n")
            f.write("1. Baseline 配置\n")
            f.write("-" * 80 + "\n")
            for key, value in BASELINE_CONFIG.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
            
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
            f.write("3. 实验配置矩阵 (FP8/BF16 x FA3_ON/FA3_OFF)\n")
            f.write("-" * 80 + "\n\n")
            f.write("                    │     FA3_OFF        │     FA3_ON         │\n")
            f.write("                    │   (TORCH_SDPA)     │   (FLASH_ATTN)     │\n")
            f.write("  ──────────────────┼────────────────────┼────────────────────┤\n")
            f.write("     BF16           │   配置 1           │   配置 2           │\n")
            f.write("  ──────────────────┼────────────────────┼────────────────────┤\n")
            f.write("     FP8            │   配置 3           │   配置 4           │\n")
            f.write("  ──────────────────┴────────────────────┴────────────────────┘\n\n")
            
            # 结果表格
            f.write("-" * 80 + "\n")
            f.write("4. 实验结果\n")
            f.write("-" * 80 + "\n\n")
            
            headers = ["Config", "Precision", "FA3", "Latency(ms)", "Throughput", "Speedup"]
            col_widths = [20, 10, 8, 14, 14, 10]
            
            header_line = "|"
            for header, width in zip(headers, col_widths):
                header_line += f" {header:^{width}} |"
            f.write(header_line + "\n")
            
            separator = "|" + "|".join(["-" * (w + 2) for w in col_widths]) + "|"
            f.write(separator + "\n")
            
            for result in self.results:
                fa3_str = "ON" if result.fa3_enabled else "OFF"
                row = "|"
                row += f" {result.config_name:<{col_widths[0]}} |"
                row += f" {result.precision_display:^{col_widths[1]}} |"
                row += f" {fa3_str:^{col_widths[2]}} |"
                row += f" {result.latency_ms:>{col_widths[3]-1}.2f} |"
                row += f" {result.throughput_img_per_sec:>{col_widths[4]-1}.4f} |"
                row += f" {result.speedup_vs_baseline:>{col_widths[5]-1}.2f}x |"
                f.write(row + "\n")
            
            f.write("\n")
            
            # FA3 加速分析
            f.write("-" * 80 + "\n")
            f.write("5. FA3 加速分析\n")
            f.write("-" * 80 + "\n\n")
            
            for precision in ["bfloat16", "float8"]:
                precision_name = "BF16" if precision == "bfloat16" else "FP8"
                fa3_off = [r for r in self.results if r.precision == precision and not r.fa3_enabled]
                fa3_on = [r for r in self.results if r.precision == precision and r.fa3_enabled]
                
                if fa3_off and fa3_on:
                    off_latency = fa3_off[0].latency_ms
                    on_latency = fa3_on[0].latency_ms
                    speedup = off_latency / on_latency
                    reduction = (1 - on_latency / off_latency) * 100
                    
                    f.write(f"  {precision_name} 精度:\n")
                    f.write(f"    FA3 OFF: {off_latency:.2f} ms\n")
                    f.write(f"    FA3 ON:  {on_latency:.2f} ms\n")
                    f.write(f"    FA3 加速比: {speedup:.2f}x\n")
                    f.write(f"    延迟降低: {reduction:.1f}%\n\n")
            
            # 精度对比
            f.write("-" * 80 + "\n")
            f.write("6. 精度对比分析\n")
            f.write("-" * 80 + "\n\n")
            
            for fa3_enabled in [False, True]:
                fa3_str = "FA3_ON" if fa3_enabled else "FA3_OFF"
                bf16 = [r for r in self.results if r.precision == "bfloat16" and r.fa3_enabled == fa3_enabled]
                fp8 = [r for r in self.results if r.precision == "float8" and r.fa3_enabled == fa3_enabled]
                
                if bf16 and fp8:
                    f.write(f"  {fa3_str}:\n")
                    f.write(f"    BF16: {bf16[0].latency_ms:.2f} ms\n")
                    f.write(f"    FP8:  {fp8[0].latency_ms:.2f} ms\n")
                    speedup = bf16[0].latency_ms / fp8[0].latency_ms
                    f.write(f"    FP8 vs BF16 加速比: {speedup:.2f}x\n\n")
            
            # 结论
            f.write("-" * 80 + "\n")
            f.write("7. 结论与建议\n")
            f.write("-" * 80 + "\n\n")
            
            if self.results:
                best_result = min(self.results, key=lambda r: r.latency_ms)
                f.write(f"  最佳配置: {best_result.config_name}\n")
                f.write(f"    延迟: {best_result.latency_ms:.2f} ms\n")
                f.write(f"    吞吐量: {best_result.throughput_img_per_sec:.4f} img/s\n\n")
                
                f.write("  建议:\n")
                f.write("    - 启用 FA3 可获得显著性能提升\n")
                f.write("    - FP8 精度可进一步降低延迟 (需验证图像质量)\n")
                f.write("    - 生产环境推荐: BF16 + FA3_ON\n")
            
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
            print(f"{'Config':<20} {'Precision':<10} {'FA3':<8} {'Latency(ms)':<14} {'Throughput':<14} {'Speedup':<10}")
            print("-" * 80)
            
            for r in self.results:
                fa3_str = "ON" if r.fa3_enabled else "OFF"
                print(f"{r.config_name:<20} {r.precision_display:<10} {fa3_str:<8} {r.latency_ms:<14.2f} {r.throughput_img_per_sec:<14.4f} {r.speedup_vs_baseline:.2f}x")
            
            print("=" * 80)
            
            # FA3 加速对比
            print("\n🚀 FA3 加速效果:")
            for precision in ["bfloat16", "float8"]:
                precision_name = "BF16" if precision == "bfloat16" else "FP8"
                fa3_off = [r for r in self.results if r.precision == precision and not r.fa3_enabled]
                fa3_on = [r for r in self.results if r.precision == precision and r.fa3_enabled]
                
                if fa3_off and fa3_on:
                    speedup = fa3_off[0].latency_ms / fa3_on[0].latency_ms
                    print(f"  {precision_name}: FA3 加速 {speedup:.2f}x")
            
            # 最佳配置
            best = min(self.results, key=lambda r: r.latency_ms)
            print(f"\n🏆 最佳配置: {best.config_name} (延迟: {best.latency_ms:.2f} ms)")
        
        print("\n" + "=" * 80)
        print("📁 输出文件:")
        print(f"  报告: {self.output_dir / 'baseline_report.txt'}")
        print(f"  JSON: {self.output_dir / 'baseline_results.json'}")
        print(f"  CSV:  {self.output_dir / 'baseline_results.csv'}")
        print(f"  图片: {self.images_output_dir}")
        print("=" * 80)


def main():
    """主函数"""
    experiment = PrecisionFA3BaselineExperiment()
    experiment.run_all_experiments()


if __name__ == '__main__':
    main()
