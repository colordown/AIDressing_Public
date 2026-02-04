#!/usr/bin/env python3
"""
CFG 实验质量评估报告生成器
========================
计算 Steps × CFG 实验结果与 Baseline 图片的质量对比

质量指标:
- FID (Inception 特征距离): 使用单图对比的 Inception Distance，越小越相似
- SSIM (结构相似性): 越大越好，范围 [0, 1]
- LPIPS (感知距离): 越小越好，0 表示完全相同

Baseline: 100 步生成的图片
"""

import json
import os
import gc
import base64
import io
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

import torch
import numpy as np
from PIL import Image

# 环境配置
os.environ['HF_HOME'] = '/nvme/huggingface_cache'

# ================================================================================
# 路径配置
# ================================================================================

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
STEPS_CFG_DIR = RESULTS_DIR / "steps_cfg_baseline"
BASELINE_DIR = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "baseline"

# 输入图片路径
MODEL_IMAGE = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "models" / "model_1_17532573963501941425.jpg"
CLOTHES_IMAGE = PROJECT_ROOT / "virtual_tryon_pictures" / "photos" / "clothes" / "upper_body" / "upper_body_1.jpg"

# Baseline 图片（100步）
BASELINE_IMAGE = BASELINE_DIR / "baseline_100steps_model_1_17532573963501941425_upper_body_1.png"

# 输出
OUTPUT_HTML = RESULTS_DIR / "cfg_quality_report.html"
OUTPUT_JSON = RESULTS_DIR / "cfg_quality_scores.json"


# ================================================================================
# 图像质量评估类（简化版，专注于 FID/SSIM/LPIPS）
# ================================================================================

class SimpleQualityEvaluator:
    """简化版图像质量评估器"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        print(f"Initializing quality evaluator on {device}...")
        
        # 加载 Inception 模型（用于 FID / Inception Distance）
        self.inception_model = None
        self.inception_transform = None
        try:
            from torchvision import transforms
            from torchvision.models import inception_v3, Inception_V3_Weights
            
            self.inception_model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
            self.inception_model.fc = torch.nn.Identity()  # 移除最后一层，获取特征
            self.inception_model = self.inception_model.to(device).eval()
            
            self.inception_transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            print("  ✓ Inception-v3 model loaded (for FID)")
        except Exception as e:
            print(f"  ✗ Failed to load Inception: {e}")
        
        # 加载 LPIPS 模型
        self.lpips_model = None
        try:
            import lpips
            self.lpips_model = lpips.LPIPS(net='alex').to(device)
            print("  ✓ LPIPS model loaded (AlexNet backbone)")
        except Exception as e:
            print(f"  ✗ Failed to load LPIPS: {e}")
        
        # SSIM 检查
        try:
            from skimage.metrics import structural_similarity
            self.ssim_available = True
            print("  ✓ SSIM available (skimage)")
        except ImportError:
            self.ssim_available = False
            print("  ✗ SSIM not available")
    
    def compute_inception_distance(
        self,
        baseline_img: Image.Image,
        output_img: Image.Image
    ) -> float:
        """
        计算两张图片的 Inception Feature Distance（单图版 FID 替代）
        
        使用 Inception-v3 提取特征向量，计算余弦距离。
        
        Args:
            baseline_img: Baseline 图片（高质量参考）
            output_img: 生成的输出图片
        
        Returns:
            余弦距离值 [0, 2]，越小越相似。0 = 完全相同
        """
        if self.inception_model is None:
            return -1.0
        
        with torch.no_grad():
            # 提取 baseline 特征
            baseline_tensor = self.inception_transform(baseline_img).unsqueeze(0).to(self.device)
            baseline_feat = self.inception_model(baseline_tensor).cpu().numpy().flatten()
            
            # 提取输出图片特征
            output_tensor = self.inception_transform(output_img).unsqueeze(0).to(self.device)
            output_feat = self.inception_model(output_tensor).cpu().numpy().flatten()
        
        # 计算余弦距离 = 1 - 余弦相似度
        cos_sim = np.dot(baseline_feat, output_feat) / (
            np.linalg.norm(baseline_feat) * np.linalg.norm(output_feat) + 1e-8
        )
        cos_distance = 1.0 - cos_sim
        
        return float(cos_distance)
    
    def compute_ssim(
        self,
        baseline_img: Image.Image,
        output_img: Image.Image
    ) -> float:
        """
        计算 SSIM (结构相似性指数)
        
        Args:
            baseline_img: Baseline 图片
            output_img: 生成的输出图片
        
        Returns:
            SSIM 值 [0, 1]，越大越相似。1 = 完全相同
        """
        if not self.ssim_available:
            return -1.0
        
        from skimage.metrics import structural_similarity as ssim_func
        
        # 转换为 numpy 数组
        baseline_np = np.array(baseline_img.convert('RGB')).astype(np.float32) / 255.0
        output_np = np.array(output_img.convert('RGB')).astype(np.float32) / 255.0
        
        # 确保尺寸相同（将 output 调整到 baseline 尺寸）
        if baseline_np.shape != output_np.shape:
            output_resized = output_img.resize(baseline_img.size, Image.LANCZOS)
            output_np = np.array(output_resized.convert('RGB')).astype(np.float32) / 255.0
        
        # 计算 SSIM
        ssim_val = ssim_func(baseline_np, output_np, data_range=1.0, channel_axis=2)
        
        return float(ssim_val)
    
    def compute_lpips(
        self,
        baseline_img: Image.Image,
        output_img: Image.Image
    ) -> float:
        """
        计算 LPIPS (Learned Perceptual Image Patch Similarity)
        
        使用 AlexNet 深度特征计算感知距离。
        
        Args:
            baseline_img: Baseline 图片
            output_img: 生成的输出图片
        
        Returns:
            LPIPS 值 [0, 1+]，越小越相似。0 = 完全相同
        """
        if self.lpips_model is None:
            return -1.0
        
        def img_to_tensor(img: Image.Image) -> torch.Tensor:
            img = img.convert('RGB').resize((256, 256), Image.LANCZOS)
            arr = np.array(img).astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5  # 归一化到 [-1, 1]
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device)
        
        baseline_tensor = img_to_tensor(baseline_img)
        output_tensor = img_to_tensor(output_img)
        
        with torch.no_grad():
            lpips_val = self.lpips_model(baseline_tensor, output_tensor)
        
        return float(lpips_val.item())
    
    def evaluate(
        self,
        baseline_img: Image.Image,
        output_img: Image.Image
    ) -> Dict[str, float]:
        """
        计算所有质量指标
        
        Args:
            baseline_img: Baseline 高质量参考图片（100步生成）
            output_img: CFG 实验生成的图片
        
        Returns:
            {
                'fid': Inception Distance (越小越好),
                'ssim': 结构相似性 (越大越好),
                'lpips': 感知距离 (越小越好)
            }
        """
        return {
            'fid': self.compute_inception_distance(baseline_img, output_img),
            'ssim': self.compute_ssim(baseline_img, output_img),
            'lpips': self.compute_lpips(baseline_img, output_img)
        }
    
    def cleanup(self):
        """清理资源"""
        del self.inception_model
        del self.lpips_model
        gc.collect()
        torch.cuda.empty_cache()


# ================================================================================
# 报告生成
# ================================================================================

def image_to_base64(image_path: str, max_size: int = 250) -> str:
    """将图片转换为 base64"""
    try:
        if not os.path.exists(image_path):
            return ""
        
        img = Image.open(image_path)
        # 调整大小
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
        img.save(buffer, format='JPEG', quality=85)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        print(f"Error: {e}")
        return ""


def load_cfg_results() -> Dict[str, Any]:
    """加载 CFG 实验结果"""
    json_path = STEPS_CFG_DIR / "steps_cfg_results.json"
    with open(json_path, 'r') as f:
        return json.load(f)


def generate_html_report(
    quality_scores: List[Dict[str, Any]],
    baseline_info: Dict[str, Any],
    system_info: Dict[str, Any]
):
    """生成 HTML 报告"""
    
    # 预加载图片
    baseline_b64 = image_to_base64(str(BASELINE_IMAGE), max_size=200)
    model_b64 = image_to_base64(str(MODEL_IMAGE), max_size=150)
    clothes_b64 = image_to_base64(str(CLOTHES_IMAGE), max_size=150)
    
    # 按 Steps 和 CFG 组织数据
    steps_values = sorted(set(s['steps'] for s in quality_scores))
    cfg_values = sorted(set(s['cfg'] for s in quality_scores))
    
    # 创建查找表
    score_map = {(s['steps'], s['cfg']): s for s in quality_scores}
    
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CFG 实验质量评估报告</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1c2e 0%, #2d3154 100%);
            color: #e0e0e0;
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        
        h1 {{ 
            text-align: center; 
            font-size: 2rem; 
            margin-bottom: 10px;
            background: linear-gradient(90deg, #00d4ff, #7c3aed);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .subtitle {{ text-align: center; color: #888; margin-bottom: 30px; }}
        
        .card {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .card h2 {{
            font-size: 1.2rem;
            margin-bottom: 15px;
            color: #00d4ff;
        }}
        
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .info-item {{
            background: rgba(0,0,0,0.2);
            padding: 10px;
            border-radius: 8px;
        }}
        .info-label {{ color: #888; font-size: 0.85rem; }}
        .info-value {{ font-weight: bold; color: #fff; }}
        
        .baseline-section {{
            display: flex;
            gap: 20px;
            align-items: center;
            flex-wrap: wrap;
        }}
        .baseline-section img {{
            border-radius: 8px;
            border: 2px solid #00d4ff;
        }}
        .baseline-info {{ flex: 1; min-width: 250px; }}
        
        .metrics-legend {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin: 20px 0;
        }}
        .metric-box {{
            background: rgba(0,0,0,0.3);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-box h4 {{ color: #00d4ff; margin-bottom: 5px; }}
        .metric-box p {{ font-size: 0.85rem; color: #aaa; }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 12px 8px;
            text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        th {{
            background: rgba(0,212,255,0.2);
            font-weight: 600;
        }}
        tr:hover {{ background: rgba(255,255,255,0.05); }}
        
        .score-good {{ color: #27ae60; }}
        .score-medium {{ color: #f39c12; }}
        .score-bad {{ color: #e74c3c; }}
        
        .output-img {{
            width: 120px;
            height: auto;
            border-radius: 6px;
            cursor: pointer;
            transition: transform 0.2s;
        }}
        .output-img:hover {{ transform: scale(1.1); }}
        
        .heatmap-cell {{
            font-weight: bold;
            padding: 8px 4px;
        }}
        
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-top: 20px;
        }}
        .summary-card {{
            background: linear-gradient(135deg, rgba(0,212,255,0.1), rgba(124,58,237,0.1));
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .summary-card .big-number {{
            font-size: 2rem;
            font-weight: bold;
            color: #00d4ff;
        }}
        .summary-card .label {{
            color: #888;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎨 CFG 实验质量评估报告</h1>
        <p class="subtitle">Steps × CFG 实验结果与 Baseline (100步) 的质量对比分析</p>
        
        <!-- 系统信息 -->
        <div class="card">
            <h2>📊 系统信息</h2>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">GPU</div>
                    <div class="info-value">{system_info.get('gpu_name', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">显存</div>
                    <div class="info-value">{system_info.get('gpu_memory_total_gb', 0):.1f} GB</div>
                </div>
                <div class="info-item">
                    <div class="info-label">vLLM-Omni</div>
                    <div class="info-value">{system_info.get('vllm_omni_version', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">生成时间</div>
                    <div class="info-value">{datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
                </div>
            </div>
        </div>
        
        <!-- Baseline 信息 -->
        <div class="card">
            <h2>🎯 Baseline 参考图片</h2>
            <div class="baseline-section">
                <div>
                    <img src="{baseline_b64}" alt="Baseline" style="max-height: 200px;">
                    <p style="text-align: center; margin-top: 5px; color: #00d4ff;">100 Steps Baseline</p>
                </div>
                <div class="baseline-info">
                    <div class="info-grid">
                        <div class="info-item">
                            <div class="info-label">Baseline 配置</div>
                            <div class="info-value">100 Steps, CFG=4</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">模型</div>
                            <div class="info-value">Qwen-Image-Edit-2511</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">精度</div>
                            <div class="info-value">BFloat16 + FA3</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">说明</div>
                            <div class="info-value">所有实验图片与此 Baseline 对比</div>
                        </div>
                    </div>
                </div>
                <div style="display: flex; gap: 10px;">
                    <div style="text-align: center;">
                        <img src="{clothes_b64}" alt="Clothes" style="max-height: 100px; border-radius: 6px;">
                        <p style="font-size: 0.8rem; color: #888; margin-top: 3px;">服装</p>
                    </div>
                    <div style="text-align: center;">
                        <img src="{model_b64}" alt="Model" style="max-height: 100px; border-radius: 6px;">
                        <p style="font-size: 0.8rem; color: #888; margin-top: 3px;">模特</p>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- 指标说明 -->
        <div class="card">
            <h2>📐 质量指标说明</h2>
            <div class="metrics-legend">
                <div class="metric-box">
                    <h4>FID (Inception Distance)</h4>
                    <p>使用 Inception-v3 提取特征，计算余弦距离</p>
                    <p style="color: #27ae60; margin-top: 5px;">↓ 越小越好 (0 = 完全相同)</p>
                </div>
                <div class="metric-box">
                    <h4>SSIM (结构相似性)</h4>
                    <p>衡量亮度、对比度、结构的相似程度</p>
                    <p style="color: #27ae60; margin-top: 5px;">↑ 越大越好 (1 = 完全相同)</p>
                </div>
                <div class="metric-box">
                    <h4>LPIPS (感知距离)</h4>
                    <p>使用 AlexNet 深度特征计算感知差异</p>
                    <p style="color: #27ae60; margin-top: 5px;">↓ 越小越好 (0 = 完全相同)</p>
                </div>
            </div>
        </div>
        
        <!-- 详细结果表格 -->
        <div class="card">
            <h2>📋 详细质量评估结果</h2>
            <table>
                <thead>
                    <tr>
                        <th>配置</th>
                        <th>Steps</th>
                        <th>CFG</th>
                        <th>延迟 (ms)</th>
                        <th>FID ↓</th>
                        <th>SSIM ↑</th>
                        <th>LPIPS ↓</th>
                        <th>输出图片</th>
                    </tr>
                </thead>
                <tbody>
"""

    # 添加每行数据
    for score in quality_scores:
        # 确定颜色等级
        fid = score.get('fid', -1)
        ssim = score.get('ssim', -1)
        lpips_val = score.get('lpips', -1)
        
        # FID 评级 (越小越好)
        if fid >= 0:
            if fid < 0.05:
                fid_class = "score-good"
            elif fid < 0.15:
                fid_class = "score-medium"
            else:
                fid_class = "score-bad"
            fid_str = f'<span class="{fid_class}">{fid:.4f}</span>'
        else:
            fid_str = "N/A"
        
        # SSIM 评级 (越大越好)
        if ssim >= 0:
            if ssim > 0.85:
                ssim_class = "score-good"
            elif ssim > 0.70:
                ssim_class = "score-medium"
            else:
                ssim_class = "score-bad"
            ssim_str = f'<span class="{ssim_class}">{ssim:.4f}</span>'
        else:
            ssim_str = "N/A"
        
        # LPIPS 评级 (越小越好)
        if lpips_val >= 0:
            if lpips_val < 0.15:
                lpips_class = "score-good"
            elif lpips_val < 0.30:
                lpips_class = "score-medium"
            else:
                lpips_class = "score-bad"
            lpips_str = f'<span class="{lpips_class}">{lpips_val:.4f}</span>'
        else:
            lpips_str = "N/A"
        
        # 图片
        img_b64 = score.get('image_b64', '')
        img_html = f'<img src="{img_b64}" class="output-img">' if img_b64 else 'N/A'
        
        html += f"""
                    <tr>
                        <td><strong>{score['config_name']}</strong></td>
                        <td>{score['steps']}</td>
                        <td>{score['cfg']}</td>
                        <td>{score.get('latency_ms', 'N/A'):.1f}</td>
                        <td>{fid_str}</td>
                        <td>{ssim_str}</td>
                        <td>{lpips_str}</td>
                        <td>{img_html}</td>
                    </tr>
"""

    html += """
                </tbody>
            </table>
        </div>
"""

    # 添加热力图表格（按 Steps x CFG 矩阵）
    html += """
        <!-- FID 热力图 -->
        <div class="card">
            <h2>🔥 FID 热力图 (Steps × CFG)</h2>
            <p style="color: #888; margin-bottom: 10px;">值越小越好（与 100 Steps Baseline 越接近）</p>
            <table>
                <thead>
                    <tr>
                        <th>Steps \\ CFG</th>
"""
    for cfg in cfg_values:
        html += f"<th>CFG={cfg}</th>"
    html += "</tr></thead><tbody>"
    
    for steps in steps_values:
        html += f"<tr><td><strong>{steps} Steps</strong></td>"
        for cfg in cfg_values:
            key = (steps, cfg)
            if key in score_map:
                fid = score_map[key].get('fid', -1)
                if fid >= 0:
                    # 计算热力图颜色
                    if fid < 0.03:
                        bg_color = "rgba(39, 174, 96, 0.6)"
                    elif fid < 0.08:
                        bg_color = "rgba(39, 174, 96, 0.3)"
                    elif fid < 0.15:
                        bg_color = "rgba(243, 156, 18, 0.4)"
                    else:
                        bg_color = "rgba(231, 76, 60, 0.4)"
                    html += f'<td class="heatmap-cell" style="background: {bg_color}">{fid:.4f}</td>'
                else:
                    html += "<td>N/A</td>"
            else:
                html += "<td>-</td>"
        html += "</tr>"
    
    html += "</tbody></table></div>"
    
    # SSIM 热力图
    html += """
        <div class="card">
            <h2>🔥 SSIM 热力图 (Steps × CFG)</h2>
            <p style="color: #888; margin-bottom: 10px;">值越大越好（与 100 Steps Baseline 结构越相似）</p>
            <table>
                <thead>
                    <tr>
                        <th>Steps \\ CFG</th>
"""
    for cfg in cfg_values:
        html += f"<th>CFG={cfg}</th>"
    html += "</tr></thead><tbody>"
    
    for steps in steps_values:
        html += f"<tr><td><strong>{steps} Steps</strong></td>"
        for cfg in cfg_values:
            key = (steps, cfg)
            if key in score_map:
                ssim = score_map[key].get('ssim', -1)
                if ssim >= 0:
                    if ssim > 0.90:
                        bg_color = "rgba(39, 174, 96, 0.6)"
                    elif ssim > 0.80:
                        bg_color = "rgba(39, 174, 96, 0.3)"
                    elif ssim > 0.70:
                        bg_color = "rgba(243, 156, 18, 0.4)"
                    else:
                        bg_color = "rgba(231, 76, 60, 0.4)"
                    html += f'<td class="heatmap-cell" style="background: {bg_color}">{ssim:.4f}</td>'
                else:
                    html += "<td>N/A</td>"
            else:
                html += "<td>-</td>"
        html += "</tr>"
    
    html += "</tbody></table></div>"
    
    # LPIPS 热力图
    html += """
        <div class="card">
            <h2>🔥 LPIPS 热力图 (Steps × CFG)</h2>
            <p style="color: #888; margin-bottom: 10px;">值越小越好（与 100 Steps Baseline 感知差异越小）</p>
            <table>
                <thead>
                    <tr>
                        <th>Steps \\ CFG</th>
"""
    for cfg in cfg_values:
        html += f"<th>CFG={cfg}</th>"
    html += "</tr></thead><tbody>"
    
    for steps in steps_values:
        html += f"<tr><td><strong>{steps} Steps</strong></td>"
        for cfg in cfg_values:
            key = (steps, cfg)
            if key in score_map:
                lpips_val = score_map[key].get('lpips', -1)
                if lpips_val >= 0:
                    if lpips_val < 0.10:
                        bg_color = "rgba(39, 174, 96, 0.6)"
                    elif lpips_val < 0.20:
                        bg_color = "rgba(39, 174, 96, 0.3)"
                    elif lpips_val < 0.30:
                        bg_color = "rgba(243, 156, 18, 0.4)"
                    else:
                        bg_color = "rgba(231, 76, 60, 0.4)"
                    html += f'<td class="heatmap-cell" style="background: {bg_color}">{lpips_val:.4f}</td>'
                else:
                    html += "<td>N/A</td>"
            else:
                html += "<td>-</td>"
        html += "</tr>"
    
    html += "</tbody></table></div>"
    
    # 总结
    # 找到最佳配置
    valid_scores = [s for s in quality_scores if s.get('ssim', -1) >= 0]
    if valid_scores:
        best_ssim = max(valid_scores, key=lambda x: x.get('ssim', 0))
        best_lpips = min(valid_scores, key=lambda x: x.get('lpips', 999))
        best_fid = min(valid_scores, key=lambda x: x.get('fid', 999))
        
        html += f"""
        <div class="card">
            <h2>🏆 最佳配置推荐</h2>
            <div class="summary-grid">
                <div class="summary-card">
                    <div class="big-number">{best_ssim['config_name']}</div>
                    <div class="label">最高 SSIM: {best_ssim.get('ssim', 0):.4f}</div>
                </div>
                <div class="summary-card">
                    <div class="big-number">{best_lpips['config_name']}</div>
                    <div class="label">最低 LPIPS: {best_lpips.get('lpips', 0):.4f}</div>
                </div>
                <div class="summary-card">
                    <div class="big-number">{best_fid['config_name']}</div>
                    <div class="label">最低 FID: {best_fid.get('fid', 0):.4f}</div>
                </div>
            </div>
        </div>
"""
    
    html += """
    </div>
</body>
</html>
"""
    
    return html


def main():
    """主函数"""
    print("=" * 60)
    print("CFG 实验质量评估报告生成器")
    print("=" * 60)
    
    # 检查 Baseline 图片
    if not BASELINE_IMAGE.exists():
        print(f"ERROR: Baseline image not found: {BASELINE_IMAGE}")
        print("Please run generate_baseline_images.py first")
        return
    
    print(f"Baseline image: {BASELINE_IMAGE}")
    
    # 加载 CFG 实验结果
    print("\nLoading CFG experiment results...")
    cfg_data = load_cfg_results()
    system_info = cfg_data.get("system_info", {})
    
    # 加载 Baseline 图片
    baseline_img = Image.open(BASELINE_IMAGE).convert('RGB')
    print(f"Baseline image size: {baseline_img.size}")
    
    # 初始化质量评估器
    print("\nInitializing quality evaluator...")
    evaluator = SimpleQualityEvaluator(device="cuda" if torch.cuda.is_available() else "cpu")
    
    # 计算每个配置的质量分数
    quality_scores = []
    results = cfg_data.get("results", [])
    
    print(f"\nEvaluating {len(results)} configurations...")
    
    for result in results:
        config_name = result.get("config_name", "Unknown")
        steps = result.get("num_inference_steps", 0)
        cfg = result.get("true_cfg_scale", 0)
        latency = result.get("avg_latency_ms", 0)
        output_path = result.get("output_image", "")
        
        print(f"\n  Evaluating {config_name}...")
        
        # 查找输出图片
        if not output_path or not os.path.exists(output_path):
            # 尝试标准路径
            output_path = STEPS_CFG_DIR / "output_images" / f"{config_name}.png"
        
        if os.path.exists(str(output_path)):
            output_img = Image.open(str(output_path)).convert('RGB')
            
            # 计算质量指标（与 Baseline 对比）
            scores = evaluator.evaluate(baseline_img, output_img)
            
            print(f"    FID: {scores['fid']:.4f}, SSIM: {scores['ssim']:.4f}, LPIPS: {scores['lpips']:.4f}")
            
            # 转换图片为 base64
            img_b64 = image_to_base64(str(output_path), max_size=120)
            
            quality_scores.append({
                "config_name": config_name,
                "steps": steps,
                "cfg": cfg,
                "latency_ms": latency,
                "fid": scores['fid'],
                "ssim": scores['ssim'],
                "lpips": scores['lpips'],
                "image_b64": img_b64,
                "output_path": str(output_path)
            })
        else:
            print(f"    WARNING: Output image not found: {output_path}")
            quality_scores.append({
                "config_name": config_name,
                "steps": steps,
                "cfg": cfg,
                "latency_ms": latency,
                "fid": -1,
                "ssim": -1,
                "lpips": -1,
                "image_b64": "",
                "output_path": ""
            })
    
    # 清理评估器
    evaluator.cleanup()
    
    # 生成 HTML 报告
    print("\nGenerating HTML report...")
    baseline_info = {
        "steps": 100,
        "cfg": 4,
        "image_path": str(BASELINE_IMAGE)
    }
    
    html = generate_html_report(quality_scores, baseline_info, system_info)
    
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML report saved: {OUTPUT_HTML}")
    
    # 保存 JSON 结果
    json_output = {
        "baseline": baseline_info,
        "system_info": system_info,
        "quality_scores": quality_scores,
        "timestamp": datetime.now().isoformat()
    }
    
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    print(f"JSON results saved: {OUTPUT_JSON}")
    
    # 打印摘要
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    valid_scores = [s for s in quality_scores if s.get('ssim', -1) >= 0]
    if valid_scores:
        print(f"Evaluated {len(valid_scores)} configurations against Baseline (100 steps)")
        
        # 按 SSIM 排序
        sorted_by_ssim = sorted(valid_scores, key=lambda x: x.get('ssim', 0), reverse=True)
        print("\nTop 5 by SSIM (highest = most similar to baseline):")
        for i, s in enumerate(sorted_by_ssim[:5]):
            print(f"  {i+1}. {s['config_name']}: SSIM={s['ssim']:.4f}, LPIPS={s['lpips']:.4f}, FID={s['fid']:.4f}")
        
        # 按 LPIPS 排序
        sorted_by_lpips = sorted(valid_scores, key=lambda x: x.get('lpips', 999))
        print("\nTop 5 by LPIPS (lowest = most similar to baseline):")
        for i, s in enumerate(sorted_by_lpips[:5]):
            print(f"  {i+1}. {s['config_name']}: LPIPS={s['lpips']:.4f}, SSIM={s['ssim']:.4f}, FID={s['fid']:.4f}")
    
    print(f"\n✓ Report generated: {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
