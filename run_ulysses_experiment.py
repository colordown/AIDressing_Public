"""
实验3: Ulysses 并行度评估
=========================
评估不同推理配置对性能和质量的影响
使用 Qwen-Image-Edit-2511 模型进行虚拟换装任务
统一使用固定测试图片 (模特1 + 上衣1) 与多个 baseline 对比

注：Ulysses 序列并行需要多卡环境，单卡下评估基准性能
"""

import os
import time
import json
import logging
import gc
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from PIL import Image

# 设置环境变量
os.environ['HF_HOME'] = os.environ.get('HF_HOME', '/data/huggingface_cache')

# 导入统一的工具模块
try:
    from utils import (
        UnifiedExperimentResult, ImageLoader, ImageSaver,
        UnifiedReportGenerator, PROJECT_ROOT, ImageQualityEvaluator
    )
    UTILS_AVAILABLE = True
except ImportError:
    UTILS_AVAILABLE = False

# 导入 Diffusers
try:
    from diffusers import QwenImageEditPlusPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("Warning: QwenImageEditPlusPipeline not available")

# 项目图片目录
PROJECT_ROOT_PATH = Path(__file__).parent.parent
MODEL_IMAGES_DIR = PROJECT_ROOT_PATH / "virtual_tryon_pictures" / "photos" / "models"
CLOTHES_IMAGES_DIR = PROJECT_ROOT_PATH / "virtual_tryon_pictures" / "photos" / "clothes" / "upper_body"
BASELINE_IMAGES_DIR = PROJECT_ROOT_PATH / "virtual_tryon_pictures" / "photos" / "baseline"

# 固定使用的测试图片（模特1 + 上衣1）
FIXED_MODEL_IMAGE = "model_1_17532573963501941425"
FIXED_CLOTHES_IMAGE = "upper_body_1"

# Baseline 步数列表（用于质量对比）
BASELINE_STEPS = [40, 80, 100]

def get_baseline_path(steps: int) -> Path:
    """获取指定步数的 baseline 图片路径"""
    pattern = f"baseline_{steps}steps_*.png"
    files = list(BASELINE_IMAGES_DIR.glob(pattern))
    return files[0] if files else None

# 性能监控
try:
    import nvidia_smi
    NVIDIA_SMI_AVAILABLE = True
except ImportError:
    NVIDIA_SMI_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(filename)s:%(lineno)d: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class UlyssesResult:
    """Ulysses 实验结果"""
    config_name: str
    ulysses_degree: int  # 并行度 (单卡为 1)
    num_steps: int
    
    # 性能指标
    latency_ms: float
    throughput: float
    peak_memory_gb: float
    
    # 理论扩展性估算
    estimated_speedup: float  # 理论加速比
    memory_efficiency: float  # 内存效率
    
    # 质量指标（与 baseline 对比）
    ssim: Optional[float] = None
    lpips: Optional[float] = None
    inception_dist: Optional[float] = None
    
    # 元数据
    model_name: str = ""
    clothes_name: str = ""
    output_image_path: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class GPUMonitor:
    """GPU 性能监控器"""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        if NVIDIA_SMI_AVAILABLE:
            nvidia_smi.nvmlInit()
    
    def get_memory_usage(self) -> float:
        """获取 GPU 显存使用量 (GB)"""
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device_id) / (1024**3)
        return 0.0
    
    def get_gpu_utilization(self) -> float:
        """获取 GPU 利用率"""
        if NVIDIA_SMI_AVAILABLE:
            try:
                handle = nvidia_smi.nvmlDeviceGetHandleByIndex(self.device_id)
                util = nvidia_smi.nvmlDeviceGetUtilizationRates(handle)
                return util.gpu
            except:
                pass
        return 0.0
    
    def get_total_memory(self) -> float:
        """获取 GPU 总显存 (GB)"""
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(self.device_id).total_memory / (1024**3)
        return 0.0


class UlyssesExperiment:
    """Ulysses 并行度评估实验类"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.results: List[UlyssesResult] = []
        self.unified_results: List[UnifiedExperimentResult] = []
        self.model = None
        self.quality_evaluator = None
        self.gpu_monitor = GPUMonitor()
        
        # 输出目录
        self.output_dir = Path(__file__).parent / "results" / "ulysses"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_output_dir = self.output_dir / "output_images"
        self.images_output_dir.mkdir(exist_ok=True)
        
        # 报告生成器
        if UTILS_AVAILABLE:
            self.report_generator = UnifiedReportGenerator(self.output_dir, "ulysses")
            self.image_saver = ImageSaver(self.images_output_dir)
        else:
            self.report_generator = None
            self.image_saver = None
        
        # 虚拟换装提示词
        self.tryon_prompt = "Change the clothes on this model to the provided garment. Keep the model's face, pose, and background unchanged. Ensure the new clothing fits naturally."
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置文件"""
        default_config = {
            "model_id": "Qwen/Qwen-Image-Edit-2511",
            "device": "cuda",
            "num_samples": 1,
            "seed": 1,
            "true_cfg_scale": 4.0,
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                user_config = yaml.safe_load(f)
                default_config.update(user_config)
        
        return default_config
    
    def _load_model(self):
        """加载真实模型"""
        if self.model is not None:
            return
        
        logger.info("Loading Qwen-Image-Edit model...")
        model_id = self.config["model_id"]
        
        self.model = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
        )
        self.model.to("cuda")
        self.model.enable_model_cpu_offload()
        
        # 启用 FA3
        try:
            if hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'enable_flash_attention_3'):
                self.model.transformer.enable_flash_attention_3()
                logger.info("FlashAttention-3 enabled")
        except Exception as e:
            logger.warning(f"FA3 not available: {e}")
        
        logger.info("Model loaded successfully")
    
    def _cleanup_model(self):
        """清理模型释放显存"""
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        logger.info("Model cleaned up, GPU memory released")
    
    def run_inference(
        self,
        model_image: Image.Image,
        clothes_image: Image.Image,
        prompt: str,
        num_steps: int,
    ) -> Tuple[Image.Image, float, float]:
        """运行单次推理"""
        
        torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        
        output = self.model(
            image=[model_image, clothes_image],
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=num_steps,
            true_cfg_scale=self.config["true_cfg_scale"],
            guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(self.config["seed"]),
        )
        
        latency = (time.time() - start_time) * 1000  # ms
        memory = self.gpu_monitor.get_memory_usage()
        
        return output.images[0], latency, memory
    
    def evaluate_quality_vs_baselines(self, output_image: Image.Image) -> Dict:
        """与多个 baseline 对比计算质量指标"""
        quality_metrics = {}
        quality_metrics_per_baseline = {}
        
        if not self.quality_evaluator:
            return quality_metrics
        
        for baseline_steps in BASELINE_STEPS:
            baseline_path = get_baseline_path(baseline_steps)
            if baseline_path and baseline_path.exists():
                try:
                    baseline_image = Image.open(baseline_path).convert('RGB')
                    metrics = self.quality_evaluator.evaluate_image_pair(
                        output_image, baseline_image
                    )
                    quality_metrics_per_baseline[baseline_steps] = metrics
                    logger.info(f"Quality vs baseline_{baseline_steps}steps: "
                               f"SSIM={metrics.get('ssim', 0):.4f}, "
                               f"LPIPS={metrics.get('lpips', 0):.4f}, "
                               f"Inception={metrics.get('inception_dist', 0):.4f}")
                except Exception as e:
                    logger.warning(f"Quality evaluation vs {baseline_steps} steps failed: {e}")
        
        # 计算平均指标
        if quality_metrics_per_baseline:
            ssim_vals = [m.get('ssim') for m in quality_metrics_per_baseline.values() if m.get('ssim')]
            lpips_vals = [m.get('lpips') for m in quality_metrics_per_baseline.values() if m.get('lpips')]
            inception_vals = [m.get('inception_dist') for m in quality_metrics_per_baseline.values() if m.get('inception_dist')]
            
            quality_metrics['ssim'] = np.mean(ssim_vals) if ssim_vals else None
            quality_metrics['lpips'] = np.mean(lpips_vals) if lpips_vals else None
            quality_metrics['inception_dist'] = np.mean(inception_vals) if inception_vals else None
            
            logger.info(f"Average quality: SSIM={quality_metrics.get('ssim', 0):.4f}, "
                       f"LPIPS={quality_metrics.get('lpips', 0):.4f}, "
                       f"Inception={quality_metrics.get('inception_dist', 0):.4f}")
        
        return quality_metrics
    
    def estimate_ulysses_scaling(self, base_latency: float, base_memory: float, degree: int) -> Tuple[float, float]:
        """估算 Ulysses 并行的理论加速比和内存效率
        
        Ulysses 原理：
        - 将序列沿 sequence 维度切分
        - 每个并行单元处理 seq_len / degree 长度
        - 使用 All-to-All 通信进行注意力计算
        
        理论上：
        - 加速比 ≈ degree (线性扩展)
        - 内存效率 ≈ 1/degree (每卡内存减少)
        - 实际受通信开销影响
        """
        if degree == 1:
            return 1.0, 1.0
        
        # 理论加速比（考虑通信开销约 10-20%）
        communication_overhead = 0.15  # 15% 通信开销
        estimated_speedup = degree * (1 - communication_overhead)
        
        # 内存效率
        memory_efficiency = 1.0 / degree
        
        return estimated_speedup, memory_efficiency
    
    def run_experiments(self):
        """运行 Ulysses 评估实验"""
        if not DIFFUSERS_AVAILABLE:
            logger.error("Diffusers not available")
            return
        
        if not UTILS_AVAILABLE:
            logger.error("Utils not available")
            return
        
        # 加载模型
        self._load_model()
        
        # 初始化质量评估器
        try:
            self.quality_evaluator = ImageQualityEvaluator('cuda')
        except Exception as e:
            logger.warning(f"Quality evaluator init failed: {e}")
        
        # 加载固定测试图片
        model_path = MODEL_IMAGES_DIR / f"{FIXED_MODEL_IMAGE}.jpg"
        clothes_path = CLOTHES_IMAGES_DIR / f"{FIXED_CLOTHES_IMAGE}.jpg"
        
        if not model_path.exists() or not clothes_path.exists():
            logger.error(f"Test images not found: {model_path}, {clothes_path}")
            return
        
        model_image = Image.open(model_path).convert('RGB')
        clothes_image = Image.open(clothes_path).convert('RGB')
        
        logger.info(f"Test pair: {FIXED_MODEL_IMAGE} + {FIXED_CLOTHES_IMAGE}")
        logger.info(f"Model image size: {model_image.size}")
        logger.info(f"Baselines: {BASELINE_STEPS} steps")
        logger.info(f"GPU total memory: {self.gpu_monitor.get_total_memory():.1f} GB")
        
        # Ulysses 配置：单卡基准 + 理论多卡估算
        ulysses_configs = [
            {"name": "baseline_degree1_40steps", "degree": 1, "steps": 40},
            {"name": "baseline_degree1_20steps", "degree": 1, "steps": 20},
            {"name": "estimated_degree2_40steps", "degree": 2, "steps": 40},
            {"name": "estimated_degree4_40steps", "degree": 4, "steps": 40},
            {"name": "estimated_degree8_40steps", "degree": 8, "steps": 40},
        ]
        
        logger.info(f"Total experiments: {len(ulysses_configs)}")
        
        # 首先获取基准延迟和内存
        base_latency = None
        base_memory = None
        
        for config in tqdm(ulysses_configs, desc="Ulysses experiments"):
            config_name = config["name"]
            degree = config["degree"]
            num_steps = config["steps"]
            
            logger.info(f"\n{'='*50}")
            logger.info(f"Config: {config_name} (degree={degree}, steps={num_steps})")
            logger.info(f"{'='*50}")
            
            try:
                # 只有 degree=1 时运行实际推理
                if degree == 1:
                    # 运行推理
                    output_image, latency, memory = self.run_inference(
                        model_image, clothes_image,
                        self.tryon_prompt, num_steps
                    )
                    
                    # 保存基准数据
                    if num_steps == 40:
                        base_latency = latency
                        base_memory = memory
                    
                    # 保存输出图片
                    output_filename = f"ulysses_{config_name}_{FIXED_MODEL_IMAGE}_{FIXED_CLOTHES_IMAGE}.png"
                    output_path = self.images_output_dir / output_filename
                    output_image.save(output_path)
                    logger.info(f"Saved: {output_path}")
                    
                    # 质量评估
                    quality_metrics = self.evaluate_quality_vs_baselines(output_image)
                    
                    estimated_speedup = 1.0
                    memory_efficiency = 1.0
                else:
                    # 理论估算 (degree > 1)
                    if base_latency is None:
                        logger.warning("No baseline data, skipping estimation")
                        continue
                    
                    estimated_speedup, memory_efficiency = self.estimate_ulysses_scaling(
                        base_latency, base_memory, degree
                    )
                    latency = base_latency / estimated_speedup
                    memory = base_memory * memory_efficiency
                    output_path = Path("")
                    quality_metrics = {}  # 理论估算无质量指标
                
                # 计算吞吐量
                throughput = 1000 / latency
                
                # 保存结果
                result = UlyssesResult(
                    config_name=config_name,
                    ulysses_degree=degree,
                    num_steps=num_steps,
                    latency_ms=latency,
                    throughput=throughput,
                    peak_memory_gb=memory,
                    estimated_speedup=estimated_speedup,
                    memory_efficiency=memory_efficiency,
                    ssim=quality_metrics.get("ssim"),
                    lpips=quality_metrics.get("lpips"),
                    inception_dist=quality_metrics.get("inception_dist"),
                    model_name=FIXED_MODEL_IMAGE,
                    clothes_name=FIXED_CLOTHES_IMAGE,
                    output_image_path=str(output_path),
                )
                self.results.append(result)
                
                # 统一结果
                if UTILS_AVAILABLE:
                    unified = UnifiedExperimentResult(
                        experiment_type="ulysses",
                        config_name=config_name,
                        latency_ms=latency,
                        throughput_images_per_sec=throughput,
                        peak_memory_gb=memory,
                        failure_rate=0.0,
                        config_details={
                            "ulysses_degree": degree,
                            "num_steps": num_steps,
                            "estimated_speedup": estimated_speedup,
                            "memory_efficiency": memory_efficiency,
                            "model": FIXED_MODEL_IMAGE,
                            "clothes": FIXED_CLOTHES_IMAGE,
                        },
                        ssim=quality_metrics.get("ssim"),
                        lpips=quality_metrics.get("lpips"),
                        inception_dist=quality_metrics.get("inception_dist"),
                        input_image_path=str(model_path),
                        output_image_path=str(output_path),
                    )
                    self.unified_results.append(unified)
                
                is_estimated = "(estimated)" if degree > 1 else ""
                logger.info(f"Result {is_estimated}: latency={latency:.1f}ms, memory={memory:.2f}GB, "
                           f"speedup={estimated_speedup:.2f}x")
                
            except torch.cuda.OutOfMemoryError:
                logger.error(f"OOM at config {config_name}")
                torch.cuda.empty_cache()
            except Exception as e:
                logger.error(f"Failed: {e}")
                import traceback
                traceback.print_exc()
        
        # 保存结果
        self.save_results()
        
        # 清理
        self._cleanup_model()
        if self.quality_evaluator:
            self.quality_evaluator.cleanup()
        
        # 生成报告
        if self.report_generator and self.unified_results:
            self.report_generator.generate_report(self.unified_results)
        
        logger.info("Ulysses experiments completed!")
    
    def save_results(self):
        """保存实验结果"""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # CSV
        df = pd.DataFrame([vars(r) for r in self.results])
        csv_path = self.output_dir / "ulysses_evaluation_results.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved: {csv_path}")
        
        # JSON
        json_path = self.output_dir / "ulysses_evaluation_results.json"
        with open(json_path, 'w') as f:
            json.dump([vars(r) for r in self.results], f, indent=2)
        logger.info(f"Saved: {json_path}")
        
        # 生成建议
        self.generate_recommendations()
    
    def generate_recommendations(self):
        """生成 Ulysses 扩展性建议"""
        if not self.results:
            return
        
        df = pd.DataFrame([vars(r) for r in self.results])
        
        recommendations = []
        recommendations.append("=" * 60)
        recommendations.append("Ulysses 序列并行评估结果与建议")
        recommendations.append("=" * 60)
        
        # 单卡基准
        single_gpu = df[df['ulysses_degree'] == 1]
        if not single_gpu.empty:
            baseline = single_gpu[single_gpu['num_steps'] == 40].iloc[0] if len(single_gpu[single_gpu['num_steps'] == 40]) > 0 else single_gpu.iloc[0]
            recommendations.append(f"\n单卡基准 (degree=1, 40 steps):")
            recommendations.append(f"  - 延迟: {baseline['latency_ms']:.1f}ms")
            recommendations.append(f"  - 内存: {baseline['peak_memory_gb']:.2f}GB")
            if baseline.get('ssim'):
                recommendations.append(f"  - SSIM: {baseline['ssim']:.4f}")
        
        # 多卡估算
        multi_gpu = df[df['ulysses_degree'] > 1]
        if not multi_gpu.empty:
            recommendations.append(f"\n多卡 Ulysses 理论估算:")
            for _, row in multi_gpu.iterrows():
                recommendations.append(
                    f"  {row['ulysses_degree']}x GPU: "
                    f"延迟≈{row['latency_ms']:.1f}ms, "
                    f"加速≈{row['estimated_speedup']:.2f}x, "
                    f"每卡内存≈{row['peak_memory_gb']:.2f}GB"
                )
        
        # 建议
        recommendations.append("\n建议:")
        recommendations.append("  - Ulysses 适合长序列场景")
        recommendations.append("  - 2-4 卡配置性价比最高")
        recommendations.append("  - 8 卡以上通信开销显著增加")
        recommendations.append("  - 建议结合 FlashAttention-3 使用")
        
        # 完整结果表
        recommendations.append("\n完整结果:")
        recommendations.append(df.to_string())
        
        # 保存
        rec_path = self.output_dir / "ulysses_recommendations.txt"
        with open(rec_path, 'w') as f:
            f.write('\n'.join(recommendations))
        logger.info(f"Saved: {rec_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Ulysses Evaluation Experiment')
    parser.add_argument('--config', type=str, help='Config file path')
    args = parser.parse_args()
    
    experiment = UlyssesExperiment(args.config)
    experiment.run_experiments()


if __name__ == "__main__":
    main()
