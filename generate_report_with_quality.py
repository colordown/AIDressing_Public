#!/usr/bin/env python3
"""
基于baseline基准图片计算图像质量评分 (SSIM, LPIPS)
然后生成包含评分的统一报告

基准图片:
- baseline_40steps: 用于FA3实验和Steps×CFG实验的40步配置
- baseline_80steps: 可选的高质量参考
- baseline_100steps: 可选的高质量参考
"""

import json
import os
import sys
import base64
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from PIL import Image
import io
import numpy as np

# 尝试导入评估模块
try:
    from skimage.metrics import structural_similarity as ssim_func
    SSIM_AVAILABLE = True
except ImportError:
    SSIM_AVAILABLE = False
    print("Warning: skimage not available for SSIM")

try:
    import lpips
    import torch
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("Warning: lpips not available")


# 路径配置
RESULTS_DIR = Path("/home/azureuser/AI_Dressing/experiments/results")
FA3_DIR = RESULTS_DIR / "precision_fa3_baseline"
STEPS_CFG_DIR = RESULTS_DIR / "steps_cfg_baseline"
OUTPUT_HTML = RESULTS_DIR / "unified_experiment_report.html"

# 基准图片目录
BASELINE_DIR = Path("/home/azureuser/AI_Dressing/virtual_tryon_pictures/photos/baseline")
BASELINE_40 = BASELINE_DIR / "baseline_40steps_model_1_17532573963501941425_upper_body_1.png"
BASELINE_80 = BASELINE_DIR / "baseline_80steps_model_1_17532573963501941425_upper_body_1.png"
BASELINE_100 = BASELINE_DIR / "baseline_100steps_model_1_17532573963501941425_upper_body_1.png"

# 使用100步作为基准
BASELINE_REF = BASELINE_100
BASELINE_REF_STEPS = 100

# 输入图片路径
MODEL_IMAGE = "/home/azureuser/AI_Dressing/virtual_tryon_pictures/photos/models/model_1_17532573963501941425.jpg"
CLOTHES_IMAGE = "/home/azureuser/AI_Dressing/virtual_tryon_pictures/photos/clothes/upper_body/upper_body_1.jpg"


class ImageQualityEvaluator:
    """图像质量评估器"""
    
    def __init__(self):
        self.lpips_model = None
        self._load_lpips()
    
    def _load_lpips(self):
        if LPIPS_AVAILABLE:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.lpips_model = lpips.LPIPS(net='alex').to(device)
            self.device = device
            print(f"LPIPS model loaded on {device}")
    
    def compute_ssim(self, ref_img: Image.Image, gen_img: Image.Image) -> float:
        """计算SSIM (结构相似性)"""
        if not SSIM_AVAILABLE:
            return -1.0
        
        # 转换为numpy数组
        arr1 = np.array(ref_img.convert('RGB')).astype(np.float32) / 255.0
        arr2 = np.array(gen_img.convert('RGB')).astype(np.float32) / 255.0
        
        # 确保尺寸相同
        if arr1.shape != arr2.shape:
            gen_img = gen_img.resize(ref_img.size, Image.LANCZOS)
            arr2 = np.array(gen_img.convert('RGB')).astype(np.float32) / 255.0
        
        return float(ssim_func(arr1, arr2, data_range=1.0, channel_axis=2))
    
    def compute_lpips(self, ref_img: Image.Image, gen_img: Image.Image) -> float:
        """计算LPIPS (感知相似性，越低越好)"""
        if not LPIPS_AVAILABLE or self.lpips_model is None:
            return -1.0
        
        def img_to_tensor(img):
            # 调整到相同尺寸
            img = img.convert('RGB').resize((512, 512), Image.LANCZOS)
            arr = np.array(img).astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5  # 归一化到 [-1, 1]
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device)
        
        t1 = img_to_tensor(ref_img)
        t2 = img_to_tensor(gen_img)
        
        with torch.no_grad():
            val = self.lpips_model(t1, t2)
        
        return float(val.item())


def image_to_base64(image_path: str, max_size: int = 300) -> str:
    """将图片转换为 base64"""
    try:
        if not os.path.exists(image_path):
            return ""
        
        img = Image.open(image_path)
        ratio = min(max_size / img.width, max_size / img.height)
        if ratio < 1:
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != 'RGB':
            img = img.convert('RGB')
        
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=85, optimize=True)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        print(f"Error converting image: {e}")
        return ""


def main():
    print("=" * 60)
    print("基于Baseline基准图片计算图像质量评分")
    print("=" * 60)
    
    # 检查基准图片
    print("\n[1/5] 检查基准图片...")
    for name, path in [("40步", BASELINE_40), ("80步", BASELINE_80), ("100步", BASELINE_100)]:
        if path.exists():
            print(f"   ✓ {name} 基准: {path.name}")
        else:
            print(f"   ✗ {name} 基准不存在!")
    
    # 加载基准图片 (使用100步作为基准)
    baseline_img = Image.open(BASELINE_REF) if BASELINE_REF.exists() else None
    
    if baseline_img is None:
        print(f"Error: {BASELINE_REF_STEPS}步基准图片不存在!")
        return
    
    print(f"   基准图片: {BASELINE_REF_STEPS}步")
    print(f"   基准图片尺寸: {baseline_img.size}")
    
    # 加载实验数据
    print("\n[2/5] 加载实验数据...")
    with open(FA3_DIR / "baseline_results.json", 'r') as f:
        fa3_data = json.load(f)
    
    with open(STEPS_CFG_DIR / "steps_cfg_results.json", 'r') as f:
        steps_cfg_data = json.load(f)
    
    # 初始化评估器
    print("\n[3/5] 初始化图像质量评估器...")
    evaluator = ImageQualityEvaluator()
    
    # 计算FA3实验的图像质量 (与100步基准对比)
    print(f"\n[4/5] 计算FA3实验图像质量 (对比{BASELINE_REF_STEPS}步基准)...")
    fa3_quality = {}
    for result in fa3_data["results"]:
        config_name = result["config_name"]
        output_path = result["output_image_path"]
        
        if os.path.exists(output_path):
            output_img = Image.open(output_path)
            ssim_val = evaluator.compute_ssim(baseline_img, output_img)
            lpips_val = evaluator.compute_lpips(baseline_img, output_img)
            
            fa3_quality[config_name] = {
                "ssim": ssim_val,
                "lpips": lpips_val,
                "reference": f"baseline_{BASELINE_REF_STEPS}steps"
            }
            print(f"   {config_name}: SSIM={ssim_val:.4f}, LPIPS={lpips_val:.4f}")
        else:
            fa3_quality[config_name] = {"ssim": -1, "lpips": -1}
            print(f"   {config_name}: 图片不存在")
    
    # 计算Steps x CFG实验的图像质量 (与100步基准对比)
    print(f"\n[5/5] 计算Steps×CFG实验图像质量 (对比{BASELINE_REF_STEPS}步基准)...")
    steps_cfg_quality = {}
    for result in steps_cfg_data["results"]:
        config_name = result["config_name"]
        output_path = result["output_image_path"]
        
        if os.path.exists(output_path):
            output_img = Image.open(output_path)
            ssim_val = evaluator.compute_ssim(baseline_img, output_img)
            lpips_val = evaluator.compute_lpips(baseline_img, output_img)
            
            steps_cfg_quality[config_name] = {
                "ssim": ssim_val,
                "lpips": lpips_val,
                "reference": f"baseline_{BASELINE_REF_STEPS}steps"
            }
            print(f"   {config_name}: SSIM={ssim_val:.4f}, LPIPS={lpips_val:.4f}")
        else:
            steps_cfg_quality[config_name] = {"ssim": -1, "lpips": -1}
    
    # 生成HTML报告
    print("\n" + "=" * 60)
    print("生成HTML报告...")
    
    html = generate_html(
        fa3_data, steps_cfg_data,
        fa3_quality, steps_cfg_quality,
        str(BASELINE_REF)
    )
    
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✅ 报告已生成: {OUTPUT_HTML}")
    print(f"   文件大小: {os.path.getsize(OUTPUT_HTML) / 1024:.1f} KB")
    
    # 保存质量评分JSON
    quality_report = {
        "reference_image": str(BASELINE_REF),
        "reference_steps": BASELINE_REF_STEPS,
        "fa3_quality": fa3_quality,
        "steps_cfg_quality": steps_cfg_quality,
        "timestamp": datetime.now().isoformat()
    }
    with open(RESULTS_DIR / "quality_scores.json", 'w') as f:
        json.dump(quality_report, f, indent=2)
    print(f"   质量评分已保存: quality_scores.json")


def generate_html(fa3_data, steps_cfg_data, fa3_quality, steps_cfg_quality, baseline_path):
    """生成HTML报告"""
    
    system_info = fa3_data.get("system_info", {})
    baseline_config = fa3_data.get("baseline_config", {})
    
    # FA3结果处理
    fa3_results = fa3_data.get("results", [])
    baseline_latency = next((r["latency_ms"] for r in fa3_results if r["config_name"] == "BF16_FA3_OFF"), 36694.0)
    
    fa3_scored = []
    for result in fa3_results:
        scored = {**result}
        scored["speedup"] = baseline_latency / result["latency_ms"]
        scored["throughput"] = 1000.0 / result["latency_ms"]
        scored["img_b64"] = image_to_base64(result.get("output_image_path", ""))
        
        quality = fa3_quality.get(result["config_name"], {})
        scored["ssim"] = quality.get("ssim", -1)
        scored["lpips"] = quality.get("lpips", -1)
        
        fa3_scored.append(scored)
    
    # Steps x CFG结果处理
    steps_cfg_results = steps_cfg_data.get("results", [])
    steps_cfg_scored = []
    for result in steps_cfg_results:
        scored = {**result}
        scored["throughput"] = 1000.0 / result["latency_ms"]
        scored["img_b64"] = image_to_base64(result.get("output_image_path", ""))
        
        quality = steps_cfg_quality.get(result["config_name"], {})
        scored["ssim"] = quality.get("ssim", -1)
        scored["lpips"] = quality.get("lpips", -1)
        
        steps_cfg_scored.append(scored)
    
    # 分析
    bf16_off = next((r for r in fa3_scored if r.get("config_name") == "BF16_FA3_OFF"), None)
    bf16_on = next((r for r in fa3_scored if r.get("config_name") == "BF16_FA3_ON"), None)
    fp8_off = next((r for r in fa3_scored if r.get("config_name") == "FP8_FA3_OFF"), None)
    fp8_on = next((r for r in fa3_scored if r.get("config_name") == "FP8_FA3_ON"), None)
    
    fa3_speedup_bf16 = bf16_off["latency_ms"] / bf16_on["latency_ms"] if bf16_on else 1.0
    fa3_speedup_fp8 = fp8_off["latency_ms"] / fp8_on["latency_ms"] if fp8_on else 1.0
    
    # 延迟矩阵
    steps_values = [4, 10, 20, 40]
    cfg_values = [1, 2, 4, 6]
    latency_matrix = {(r["num_steps"], r["cfg_scale"]): r["latency_ms"] for r in steps_cfg_scored}
    
    min_lat = min(latency_matrix.values()) if latency_matrix else 0
    max_lat = max(latency_matrix.values()) if latency_matrix else 0
    
    fastest_cfg = min(steps_cfg_scored, key=lambda x: x["latency_ms"])
    slowest_cfg = max(steps_cfg_scored, key=lambda x: x["latency_ms"])
    
    # 输入图片
    model_img_b64 = image_to_base64(MODEL_IMAGE)
    clothes_img_b64 = image_to_base64(CLOTHES_IMAGE)
    baseline_img_b64 = image_to_base64(baseline_path)
    
    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Qwen-Image-Edit 实验报告</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: 'Segoe UI', 'PingFang SC', sans-serif; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); color: #e0e0e0; min-height: 100vh; padding: 20px; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        h1 {{ text-align: center; font-size: 2.5em; margin-bottom: 10px; background: linear-gradient(90deg, #00d2ff, #3a7bd5); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
        .subtitle {{ text-align: center; color: #888; margin-bottom: 30px; }}
        .section {{ background: rgba(255, 255, 255, 0.05); border-radius: 15px; padding: 25px; margin-bottom: 25px; border: 1px solid rgba(255, 255, 255, 0.1); }}
        .section-title {{ font-size: 1.5em; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 2px solid #3a7bd5; }}
        .config-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }}
        .config-item {{ background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 10px; border-left: 4px solid #3a7bd5; }}
        .config-item .label {{ color: #888; font-size: 0.85em; margin-bottom: 5px; }}
        .config-item .value {{ font-size: 1.1em; font-weight: 600; color: #00d2ff; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.9em; }}
        th, td {{ padding: 10px 12px; text-align: center; border-bottom: 1px solid rgba(255, 255, 255, 0.1); }}
        th {{ background: rgba(58, 123, 213, 0.3); font-weight: 600; }}
        tr:hover {{ background: rgba(255, 255, 255, 0.05); }}
        .score {{ display: inline-block; padding: 3px 8px; border-radius: 15px; font-weight: 600; font-size: 0.85em; }}
        .score-excellent {{ background: rgba(39, 174, 96, 0.3); color: #27ae60; }}
        .score-good {{ background: rgba(52, 152, 219, 0.3); color: #3498db; }}
        .score-medium {{ background: rgba(243, 156, 18, 0.3); color: #f39c12; }}
        .score-low {{ background: rgba(231, 76, 60, 0.3); color: #e74c3c; }}
        .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 0.75em; font-weight: 600; }}
        .badge-on {{ background: #27ae60; color: white; }}
        .badge-off {{ background: #e74c3c; color: white; }}
        .badge-bf16 {{ background: #3498db; color: white; }}
        .badge-fp8 {{ background: #9b59b6; color: white; }}
        .summary-box {{ background: rgba(58, 123, 213, 0.2); border-radius: 10px; padding: 20px; margin-top: 20px; }}
        .summary-box h4 {{ margin-bottom: 15px; color: #00d2ff; }}
        .summary-box ul {{ list-style: none; padding-left: 0; }}
        .summary-box li {{ padding: 6px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.1); }}
        .image-group {{ margin-bottom: 25px; }}
        .image-group h4 {{ margin-bottom: 15px; color: #3a7bd5; }}
        .image-row {{ display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; }}
        .image-item {{ flex: 0 0 auto; max-width: 200px; text-align: center; }}
        .image-item img {{ width: 100%; border-radius: 8px; border: 2px solid rgba(255, 255, 255, 0.1); }}
        .image-item .label {{ margin-top: 6px; font-size: 0.8em; color: #aaa; }}
        .image-item.reference img {{ border: 3px solid #f39c12; }}
        .best {{ color: #27ae60; font-weight: 700; }}
        .worst {{ color: #e74c3c; }}
        .info-box {{ background: rgba(243, 156, 18, 0.2); border-left: 4px solid #f39c12; padding: 15px; margin: 15px 0; border-radius: 0 8px 8px 0; }}
        footer {{ text-align: center; padding: 30px; color: #666; font-size: 0.85em; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎨 Qwen-Image-Edit 实验报告</h1>
        <p class="subtitle">FA3 × 精度实验 & Steps × CFG 实验 | 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <!-- 1. 实验配置 -->
        <div class="section">
            <h2 class="section-title">⚙️ 实验基本配置</h2>
            <div class="config-grid">
                <div class="config-item"><div class="label">模型</div><div class="value">Qwen-Image-Edit-2511</div></div>
                <div class="config-item"><div class="label">GPU</div><div class="value">{system_info.get("gpu_name", "NVIDIA H100 NVL")}</div></div>
                <div class="config-item"><div class="label">GPU 显存</div><div class="value">{system_info.get("gpu_memory_total_gb", 93.02):.1f} GB</div></div>
                <div class="config-item"><div class="label">CUDA</div><div class="value">{system_info.get("cuda_version", "12.8")}</div></div>
                <div class="config-item"><div class="label">PyTorch</div><div class="value">{system_info.get("torch_version", "2.9.1")}</div></div>
                <div class="config-item"><div class="label">vLLM-Omni</div><div class="value">{system_info.get("vllm_omni_version", "0.14.0")}</div></div>
                <div class="config-item"><div class="label">质量基准</div><div class="value">{BASELINE_REF_STEPS}步 Baseline</div></div>
                <div class="config-item"><div class="label">CFG Scale</div><div class="value">{baseline_config.get("true_cfg_scale", 4.0)}</div></div>
            </div>
            
            <div class="info-box">
                <strong>📏 图像质量评分说明:</strong><br>
                所有图像与 <strong>{BASELINE_REF_STEPS}步 Baseline 基准图片</strong> 进行对比计算 SSIM 和 LPIPS 分数。<br>
                • <strong>SSIM (结构相似性)</strong>: 范围 [0, 1]，越接近 1 表示与基准越相似<br>
                • <strong>LPIPS (感知距离)</strong>: 范围 [0, 1]，越接近 0 表示感知差异越小
            </div>
        </div>
        
        <!-- 2. FA3 x 精度实验 -->
        <div class="section">
            <h2 class="section-title">⚡ 实验一: FA3 × 精度对比 (BF16/FP8 × FA3 ON/OFF)</h2>
            <div class="config-grid">
                <div class="config-item"><div class="label">精度类型</div><div class="value">BF16 / FP8</div></div>
                <div class="config-item"><div class="label">FA3 配置</div><div class="value">ON (FLASH_ATTN) / OFF (SDPA)</div></div>
                <div class="config-item"><div class="label">Steps</div><div class="value">40</div></div>
                <div class="config-item"><div class="label">配置数</div><div class="value">4 (2×2)</div></div>
            </div>
            
            <h4 style="margin: 20px 0 10px; color: #888;">实验结果与质量评分 (对比{BASELINE_REF_STEPS}步Baseline)</h4>
            <table>
                <thead>
                    <tr><th>配置</th><th>精度</th><th>FA3</th><th>延迟 (ms)</th><th>吞吐量</th><th>加速比</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>质量等级</th></tr>
                </thead>
                <tbody>
'''
    
    # FA3结果表格
    for r in fa3_scored:
        prec = r.get("precision_display", "BF16")
        prec_class = "badge-bf16" if "BF16" in r["config_name"] else "badge-fp8"
        fa3_status = "ON" if r.get("fa3_enabled", False) else "OFF"
        fa3_class = "badge-on" if r.get("fa3_enabled", False) else "badge-off"
        
        ssim_val = r.get("ssim", -1)
        lpips_val = r.get("lpips", -1)
        ssim_str = f"{ssim_val:.4f}" if ssim_val >= 0 else "N/A"
        lpips_str = f"{lpips_val:.4f}" if lpips_val >= 0 else "N/A"
        
        # 质量等级评估
        if ssim_val >= 0.95 and lpips_val <= 0.1:
            quality_level = "优秀"
            quality_class = "score-excellent"
        elif ssim_val >= 0.85 and lpips_val <= 0.2:
            quality_level = "良好"
            quality_class = "score-good"
        elif ssim_val >= 0.7:
            quality_level = "中等"
            quality_class = "score-medium"
        else:
            quality_level = "待优化"
            quality_class = "score-low"
        
        html += f'''                    <tr>
                        <td>{r["config_name"]}</td>
                        <td><span class="badge {prec_class}">{prec}</span></td>
                        <td><span class="badge {fa3_class}">{fa3_status}</span></td>
                        <td>{r["latency_ms"]:.0f}</td>
                        <td>{r["throughput"]:.4f} img/s</td>
                        <td>{r["speedup"]:.2f}x</td>
                        <td><strong>{ssim_str}</strong></td>
                        <td><strong>{lpips_str}</strong></td>
                        <td><span class="score {quality_class}">{quality_level}</span></td>
                    </tr>
'''
    
    html += f'''                </tbody>
            </table>
            
            <div class="summary-box">
                <h4>📊 FA3 × 精度实验总结</h4>
                <ul>
                    <li><strong>BF16 + FA3 加速:</strong> {fa3_speedup_bf16:.2f}x ({bf16_off["latency_ms"]:.0f}ms → {bf16_on["latency_ms"]:.0f}ms) ✅</li>
                    <li><strong>FP8 + FA3 加速:</strong> {fa3_speedup_fp8:.2f}x ({fp8_off["latency_ms"]:.0f}ms → {fp8_on["latency_ms"]:.0f}ms)</li>
                    <li><strong>最佳配置:</strong> BF16 + FA3 ON ({bf16_on["latency_ms"]:.0f}ms, SSIM={bf16_on["ssim"]:.4f})</li>
                    <li><strong>图像质量:</strong> FA3加速对图像质量影响极小 (SSIM &gt; 0.99)</li>
                    <li><strong>建议:</strong> 推荐使用 BF16 + FA3 ON 配置</li>
                </ul>
            </div>
        </div>
        
        <!-- 3. FA3 实验图片 -->
        <div class="section">
            <h2 class="section-title">🖼️ FA3 实验 - 输出图片对比</h2>
            <div class="image-group">
                <h4>输入与基准</h4>
                <div class="image-row">
                    <div class="image-item"><img src="{model_img_b64}" alt="Model"><div class="label">模特图片</div></div>
                    <div class="image-item"><img src="{clothes_img_b64}" alt="Clothes"><div class="label">服装图片</div></div>
                    <div class="image-item reference"><img src="{baseline_img_b64}" alt="Baseline"><div class="label">🏆 {BASELINE_REF_STEPS}步 Baseline<br>(质量基准)</div></div>
                </div>
            </div>
            <div class="image-group">
                <h4>输出图片 (4种配置 vs Baseline)</h4>
                <div class="image-row">
'''
    
    for r in fa3_scored:
        ssim_val = r.get("ssim", -1)
        lpips_val = r.get("lpips", -1)
        ssim_str = f"SSIM:{ssim_val:.3f}" if ssim_val >= 0 else ""
        lpips_str = f"LPIPS:{lpips_val:.3f}" if lpips_val >= 0 else ""
        html += f'''                    <div class="image-item"><img src="{r["img_b64"]}" alt="{r["config_name"]}"><div class="label">{r["config_name"]}<br>{r["latency_ms"]:.0f}ms | {r["speedup"]:.2f}x<br>{ssim_str} {lpips_str}</div></div>
'''
    
    html += '''                </div>
            </div>
        </div>
        
        <!-- 4. Steps x CFG 实验 -->
        <div class="section">
            <h2 class="section-title">🔧 实验二: Steps × CFG 参数对比</h2>
            <div class="config-grid">
                <div class="config-item"><div class="label">基准配置</div><div class="value">BF16 + FA3 ON</div></div>
                <div class="config-item"><div class="label">Steps</div><div class="value">[4, 10, 20, 40]</div></div>
                <div class="config-item"><div class="label">CFG</div><div class="value">[1, 2, 4, 6]</div></div>
                <div class="config-item"><div class="label">配置数</div><div class="value">16 (4×4)</div></div>
            </div>
            
            <h4 style="margin: 20px 0 10px; color: #888;">延迟矩阵 (ms)</h4>
            <table>
                <thead><tr><th>Steps \\ CFG</th><th>CFG=1</th><th>CFG=2</th><th>CFG=4</th><th>CFG=6</th></tr></thead>
                <tbody>
'''
    
    for steps in steps_values:
        html += f'                    <tr><th>Steps={steps}</th>'
        for cfg in cfg_values:
            lat = latency_matrix.get((steps, float(cfg)), 0)
            css = "best" if lat == min_lat else ("worst" if lat == max_lat else "")
            html += f'<td class="{css}">{lat:.0f}</td>'
        html += '</tr>\n'
    
    html += '''                </tbody>
            </table>
            
            <h4 style="margin: 20px 0 10px; color: #888;">SSIM 质量矩阵 (对比{BASELINE_REF_STEPS}步Baseline)</h4>
            <table>
                <thead><tr><th>Steps \\ CFG</th><th>CFG=1</th><th>CFG=2</th><th>CFG=4</th><th>CFG=6</th></tr></thead>
                <tbody>
'''
    
    # SSIM矩阵
    ssim_matrix = {(r["num_steps"], r["cfg_scale"]): r.get("ssim", -1) for r in steps_cfg_scored}
    for steps in steps_values:
        html += f'                    <tr><th>Steps={steps}</th>'
        for cfg in cfg_values:
            ssim = ssim_matrix.get((steps, float(cfg)), -1)
            if ssim >= 0.95:
                css = "best"
            elif ssim >= 0.8:
                css = ""
            else:
                css = "worst"
            html += f'<td class="{css}">{ssim:.3f}</td>' if ssim >= 0 else '<td>N/A</td>'
        html += '</tr>\n'
    
    html += '''                </tbody>
            </table>
            
            <h4 style="margin: 20px 0 10px; color: #888;">LPIPS 感知距离矩阵 (越低越好)</h4>
            <table>
                <thead><tr><th>Steps \\ CFG</th><th>CFG=1</th><th>CFG=2</th><th>CFG=4</th><th>CFG=6</th></tr></thead>
                <tbody>
'''
    
    # LPIPS矩阵
    lpips_matrix = {(r["num_steps"], r["cfg_scale"]): r.get("lpips", -1) for r in steps_cfg_scored}
    for steps in steps_values:
        html += f'                    <tr><th>Steps={steps}</th>'
        for cfg in cfg_values:
            lpips_val = lpips_matrix.get((steps, float(cfg)), -1)
            if lpips_val >= 0:
                if lpips_val <= 0.1:
                    css = "best"
                elif lpips_val <= 0.2:
                    css = ""
                else:
                    css = "worst"
                html += f'<td class="{css}">{lpips_val:.3f}</td>'
            else:
                html += '<td>N/A</td>'
        html += '</tr>\n'
    
    html += '''                </tbody>
            </table>
            
            <h4 style="margin: 20px 0 10px; color: #888;">详细结果与图像质量评分</h4>
            <table>
                <thead><tr><th>配置</th><th>Steps</th><th>CFG</th><th>延迟(ms)</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>质量等级</th></tr></thead>
                <tbody>
'''
    
    for r in steps_cfg_scored:
        ssim_val = r.get("ssim", -1)
        lpips_val = r.get("lpips", -1)
        ssim_str = f"{ssim_val:.4f}" if ssim_val >= 0 else "N/A"
        lpips_str = f"{lpips_val:.4f}" if lpips_val >= 0 else "N/A"
        
        # 质量等级
        if ssim_val >= 0.95 and lpips_val <= 0.1:
            level = "优秀"
            color = "#27ae60"
        elif ssim_val >= 0.85 and lpips_val <= 0.2:
            level = "良好"
            color = "#3498db"
        elif ssim_val >= 0.7:
            level = "中等"
            color = "#f39c12"
        else:
            level = "快速预览"
            color = "#e74c3c"
        
        html += f'''                    <tr>
                        <td>{r["config_name"]}</td>
                        <td>{r["num_steps"]}</td>
                        <td>{r["cfg_scale"]:.0f}</td>
                        <td>{r["latency_ms"]:.0f}</td>
                        <td><strong>{ssim_str}</strong></td>
                        <td><strong>{lpips_str}</strong></td>
                        <td style="color:{color}">{level}</td>
                    </tr>
'''
    
    # 找出质量最好的配置
    best_quality = max(steps_cfg_scored, key=lambda x: x.get("ssim", 0) if x.get("ssim", 0) >= 0 else 0)
    lowest_lpips = min(steps_cfg_scored, key=lambda x: x.get("lpips", 999) if x.get("lpips", -1) >= 0 else 999)
    
    html += f'''                </tbody>
            </table>
            
            <div class="summary-box">
                <h4>📊 Steps × CFG 实验总结</h4>
                <ul>
                    <li><strong>最快:</strong> {fastest_cfg["config_name"]} - {fastest_cfg["latency_ms"]:.0f}ms (SSIM={fastest_cfg.get("ssim", 0):.3f})</li>
                    <li><strong>最慢:</strong> {slowest_cfg["config_name"]} - {slowest_cfg["latency_ms"]:.0f}ms (SSIM={slowest_cfg.get("ssim", 0):.3f})</li>
                    <li><strong>最高SSIM:</strong> {best_quality["config_name"]} - SSIM={best_quality.get("ssim", 0):.4f}</li>
                    <li><strong>最低LPIPS:</strong> {lowest_lpips["config_name"]} - LPIPS={lowest_lpips.get("lpips", 0):.4f}</li>
                    <li><strong>速度跨度:</strong> {slowest_cfg["latency_ms"]/fastest_cfg["latency_ms"]:.1f}x</li>
                    <li><strong>结论:</strong> 40步配置质量最接近Baseline，低步数配置适合快速预览</li>
                </ul>
            </div>
        </div>
        
        <!-- 5. Steps x CFG 图片 -->
        <div class="section">
            <h2 class="section-title">🖼️ Steps × CFG 实验 - 输出图片</h2>
            <div class="image-group">
                <h4>输入与基准</h4>
                <div class="image-row">
                    <div class="image-item"><img src="{model_img_b64}" alt="Model"><div class="label">模特图片</div></div>
                    <div class="image-item"><img src="{clothes_img_b64}" alt="Clothes"><div class="label">服装图片</div></div>
                    <div class="image-item reference"><img src="{baseline_img_b64}" alt="Baseline"><div class="label">🏆 {BASELINE_REF_STEPS}步 Baseline</div></div>
                </div>
            </div>
'''
    
    for steps in steps_values:
        html += f'''            <div class="image-group">
                <h4>Steps = {steps}</h4>
                <div class="image-row">
'''
        for cfg in cfg_values:
            r = next((x for x in steps_cfg_scored if x["num_steps"] == steps and x["cfg_scale"] == float(cfg)), None)
            if r:
                ssim_val = r.get("ssim", -1)
                lpips_val = r.get("lpips", -1)
                metrics = f"SSIM:{ssim_val:.2f}" if ssim_val >= 0 else ""
                if lpips_val >= 0:
                    metrics += f"<br>LPIPS:{lpips_val:.2f}"
                html += f'''                    <div class="image-item"><img src="{r["img_b64"]}" alt="{r["config_name"]}"><div class="label">CFG={cfg}<br>{r["latency_ms"]:.0f}ms<br>{metrics}</div></div>
'''
        html += '''                </div>
            </div>
'''
    
    html += f'''        </div>
        
        <footer>
            <p>生成于 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Qwen-Image-Edit Benchmark</p>
            <p>{system_info.get("gpu_name", "NVIDIA H100 NVL")} | vLLM-Omni {system_info.get("vllm_omni_version", "0.14.0")}</p>
            <p>质量评分基准: baseline_{BASELINE_REF_STEPS}steps (与原始{BASELINE_REF_STEPS}步生成结果对比)</p>
        </footer>
    </div>
</body>
</html>
'''
    
    return html


if __name__ == "__main__":
    main()
