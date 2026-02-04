"""
生成 Baseline 图片 (vLLM-Omni 版本)
====================================
使用 vLLM-Omni + Qwen-Image-Edit-2511 模型以高质量设置生成基准图片
用于后续实验的质量对比

设置:
- num_inference_steps: 40, 80, 100, 200
- true_cfg_scale: 4.0
- guidance_scale: 1.0
- negative_prompt: " " (保持与客户一致，使CFG生效)
- seed: 1 (固定随机种子，确保可复现)
- 精度: bfloat16
- FA3: ON (FLASH_ATTN)

框架: vLLM-Omni (与 fa3 实验和 cfg 实验保持一致)
"""

import os
import sys
import time
import gc
import json
import logging
from pathlib import Path
from datetime import datetime

import torch
from PIL import Image
from tqdm import tqdm

# ================================================================================
# 环境配置
# ================================================================================

# 使用 NVMe 磁盘存储 HuggingFace 缓存 (3.5T 空间)
os.environ['HF_HOME'] = '/nvme/huggingface_cache'

# 设置 FA3 环境变量
os.environ['DIFFUSION_ATTENTION_BACKEND'] = 'FLASH_ATTN'

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ================================================================================
# 路径设置
# ================================================================================

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_IMAGES_DIR = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "models"
CLOTHES_IMAGES_DIR = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "clothes" / "upper_body"
BASELINE_OUTPUT_DIR = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "baseline"

# ================================================================================
# Baseline 配置（与其他实验保持一致）
# ================================================================================

BASELINE_CONFIG = {
    "model_id": "Qwen/Qwen-Image-Edit-2511",
    "precision": "bfloat16",
    "true_cfg_scale": 4.0,
    "guidance_scale": 1.0,
    "seed": 1,
    "fa3_enabled": True,
    "attention_backend": "FLASH_ATTN",
}

# 负面提示词 (用于 CFG 生效 - 必须提供才能使 true_cfg_scale > 1 生效)
# 注意: 只要不是 None 就可以使 CFG 生效，保持与客户设置一致
NEGATIVE_PROMPT = " "

# 要测试的步数列表
STEPS_LIST = [40, 80, 100, 200]

# 虚拟换装提示词 (与其他实验保持一致)
TRYON_PROMPT = "让图2中的模特穿上图1中的衣服，保持模特的脸部、姿势和背景不变。"


def get_image_pairs():
    """获取模特-服装配对列表（只用图片1+服装1）"""
    pairs = []
    
    # 只使用图片1+服装1
    i = 1
    # 查找模特图片 (model_1_xxx.jpg 格式)
    model_files = list(MODEL_IMAGES_DIR.glob(f"model_{i}_*.jpg"))
    if not model_files:
        logger.warning(f"Model image {i} not found")
        return pairs
    model_path = model_files[0]
    
    # 服装图片
    clothes_path = CLOTHES_IMAGES_DIR / f"upper_body_{i}.jpg"
    if not clothes_path.exists():
        logger.warning(f"Clothes image {i} not found: {clothes_path}")
        return pairs
    
    pairs.append({
        "idx": i,
        "model_path": str(model_path),
        "clothes_path": str(clothes_path),
        "model_name": model_path.stem,
        "clothes_name": clothes_path.stem,
    })
    
    return pairs


def load_model():
    """加载 vLLM-Omni 模型"""
    logger.info("Loading Qwen-Image-Edit-2511 model via vLLM-Omni...")
    logger.info(f"  Model ID: {BASELINE_CONFIG['model_id']}")
    logger.info(f"  Precision: {BASELINE_CONFIG['precision']}")
    logger.info(f"  FA3: {'ON' if BASELINE_CONFIG['fa3_enabled'] else 'OFF'}")
    
    try:
        from vllm_omni.entrypoints.omni import Omni
        logger.info("vLLM-Omni imported successfully")
    except ImportError as e:
        logger.error(f"Failed to import vllm_omni: {e}")
        raise
    
    model_kwargs = {
        "model": BASELINE_CONFIG['model_id'],
        "dtype": BASELINE_CONFIG['precision'],
    }
    
    try:
        omni = Omni(**model_kwargs)
        logger.info("Model loaded successfully")
    except TypeError as e:
        logger.warning(f"dtype parameter not supported: {e}, using model default")
        omni = Omni(model=BASELINE_CONFIG['model_id'])
    
    # 检查显存
    memory_allocated = torch.cuda.memory_allocated() / 1e9
    logger.info(f"GPU memory allocated: {memory_allocated:.2f} GB")
    
    return omni


def generate_baseline(omni, model_image, clothes_image, num_steps):
    """使用 vLLM-Omni 生成单张 baseline 图片"""
    
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    
    # 创建 generator
    generator = torch.Generator(device='cuda').manual_seed(BASELINE_CONFIG['seed'])
    
    # 生成图片
    outputs = omni.generate(
        {
            "prompt": TRYON_PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,  # 必须提供才能使 CFG 生效
            "multi_modal_data": {"image": [clothes_image, model_image]},
        },
        OmniDiffusionSamplingParams(
            generator=generator,
            true_cfg_scale=BASELINE_CONFIG['true_cfg_scale'],
            guidance_scale=BASELINE_CONFIG['guidance_scale'],
            num_inference_steps=num_steps,
        ),
    )
    
    # 获取输出图片
    output_image = None
    first_output = outputs[0]
    if hasattr(first_output, "request_output") and first_output.request_output:
        output_image = first_output.request_output[0].images[0]
    
    return output_image


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("Baseline Image Generation (vLLM-Omni)")
    logger.info("=" * 60)
    
    # 显示完整配置
    logger.info("Configuration:")
    for key, value in BASELINE_CONFIG.items():
        logger.info(f"  {key}: {value}")
    logger.info(f"  negative_prompt: '{NEGATIVE_PROMPT}'")
    logger.info(f"  steps_list: {STEPS_LIST}")
    logger.info(f"  prompt: {TRYON_PROMPT[:50]}...")
    
    # CFG 是否会生效
    cfg_active = BASELINE_CONFIG['true_cfg_scale'] > 1 and NEGATIVE_PROMPT is not None
    logger.info(f"  CFG Active: {'YES' if cfg_active else 'NO'}")
    
    # 创建输出目录
    BASELINE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {BASELINE_OUTPUT_DIR}")
    
    # 获取图片配对
    pairs = get_image_pairs()
    logger.info(f"Found {len(pairs)} model-clothes pairs")
    
    if not pairs:
        logger.error("No image pairs found!")
        return
    
    # 加载模型
    omni = load_model()
    
    # 加载图片
    pair = pairs[0]  # 只用第一对（图片1+服装1）
    
    logger.info(f"\n{'='*40}")
    logger.info(f"Processing pair: {pair['model_name']} + {pair['clothes_name']}")
    
    model_image = Image.open(pair["model_path"]).convert('RGB')
    clothes_image = Image.open(pair["clothes_path"]).convert('RGB')
    
    logger.info(f"Model image size: {model_image.size}")
    logger.info(f"Clothes image size: {clothes_image.size}")
    logger.info(f"Steps to generate: {STEPS_LIST}")
    
    # 预热
    logger.info("\n[Warmup] Running warmup...")
    try:
        _ = generate_baseline(omni, model_image, clothes_image, num_steps=4)
        logger.info("Warmup completed")
    except Exception as e:
        logger.warning(f"Warmup failed: {e}")
    
    gc.collect()
    torch.cuda.empty_cache()
    
    # 生成 baseline 图片（针对每个步数）
    results = []
    
    for num_steps in tqdm(STEPS_LIST, desc="Generating baseline images"):
        logger.info(f"\n--- Generating with {num_steps} steps ---")
        
        # 清理缓存
        gc.collect()
        torch.cuda.empty_cache()
        
        start_time = time.time()
        try:
            output_image = generate_baseline(omni, model_image, clothes_image, num_steps)
            elapsed = time.time() - start_time
            
            if output_image is None:
                logger.error(f"✗ Failed to generate with {num_steps} steps: No output image")
                continue
            
            # 保存（文件名包含步数）
            output_filename = f"baseline_{num_steps}steps_{pair['model_name']}_{pair['clothes_name']}.png"
            output_path = BASELINE_OUTPUT_DIR / output_filename
            output_image.save(output_path)
            
            logger.info(f"✓ Generated in {elapsed:.2f}s: {output_filename}")
            logger.info(f"  Output size: {output_image.size}")
            
            results.append({
                "steps": num_steps,
                "model": pair["model_name"],
                "clothes": pair["clothes_name"],
                "output_path": str(output_path),
                "time_sec": elapsed,
                "size": list(output_image.size),
            })
            
        except Exception as e:
            logger.error(f"✗ Failed to generate with {num_steps} steps: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 清理模型
    del omni
    gc.collect()
    torch.cuda.empty_cache()
    
    # 总结
    logger.info("\n" + "=" * 60)
    logger.info("GENERATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Successfully generated: {len(results)}/{len(STEPS_LIST)} images")
    logger.info(f"Output directory: {BASELINE_OUTPUT_DIR}")
    
    for r in results:
        logger.info(f"  [{r['steps']} steps] {r['output_path']} ({r['time_sec']:.1f}s)")
    
    # 保存生成记录
    record_path = BASELINE_OUTPUT_DIR / "generation_record.json"
    with open(record_path, 'w') as f:
        json.dump({
            "config": BASELINE_CONFIG,
            "negative_prompt": NEGATIVE_PROMPT,
            "steps_list": STEPS_LIST,
            "prompt": TRYON_PROMPT,
            "timestamp": datetime.now().isoformat(),
            "framework": "vLLM-Omni",
            "results": results,
        }, f, indent=2)
    
    logger.info(f"Generation record saved: {record_path}")


if __name__ == "__main__":
    main()
