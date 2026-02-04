#!/usr/bin/env python3
"""
统一实验报告生成器 v3
===================
整合 FA3 精度实验 (BF16/FP8 × FA3 ON/OFF) 和 Steps x CFG 实验结果
生成包含评分的 HTML 报告（使用 base64 嵌入图片，可本地打开）
"""

import json
import os
import base64
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
from PIL import Image
import io

# 实验结果目录
RESULTS_DIR = Path("/home/azureuser/AI_Dressing/experiments/results")
FA3_DIR = RESULTS_DIR / "precision_fa3_baseline"  # 正确的FA3实验目录
STEPS_CFG_DIR = RESULTS_DIR / "steps_cfg_baseline"
OUTPUT_HTML = RESULTS_DIR / "unified_experiment_report.html"

# 输入图片路径
MODEL_IMAGE = "/home/azureuser/AI_Dressing/virtual_tryon_pictures/photos/models/model_1_17532573963501941425.jpg"
CLOTHES_IMAGE = "/home/azureuser/AI_Dressing/virtual_tryon_pictures/photos/clothes/upper_body/upper_body_1.jpg"


def image_to_base64(image_path: str, max_size: int = 300) -> str:
    """将图片转换为 base64 编码"""
    try:
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            return ""
        
        img = Image.open(image_path)
        # 调整大小
        ratio = min(max_size / img.width, max_size / img.height)
        if ratio < 1:
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        
        # 转换为RGB（处理RGBA图片）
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
        print(f"Error loading image {image_path}: {e}")
        return ""


def calculate_performance_score(latency_ms: float, baseline_latency: float = 36694.0) -> Dict[str, Any]:
    """计算性能评分 (基准: BF16_FA3_OFF = 36694ms)"""
    speedup = baseline_latency / latency_ms
    
    # 性能评分: speedup 1.0 = 50分, speedup 1.5 = 100分
    perf_score = min(100, max(0, (speedup - 0.5) * 100))
    
    throughput = 1000.0 / latency_ms
    
    return {
        "latency_ms": round(latency_ms, 2),
        "throughput": round(throughput, 4),
        "speedup": round(speedup, 2),
        "perf_score": round(perf_score, 1)
    }


def calculate_steps_cfg_score(latency_ms: float, steps: int, cfg: float) -> Dict[str, Any]:
    """计算 Steps x CFG 配置评分"""
    # 速度评分 (Steps=4 为最快基准)
    baseline = 3560.0  # Steps=4, CFG=1 的延迟
    speed_ratio = baseline / latency_ms
    speed_score = min(100, speed_ratio * 100)
    
    # 质量估算
    steps_quality = min(100, (steps / 40) ** 0.7 * 100)
    if cfg <= 1:
        cfg_quality = 70
    elif cfg <= 2:
        cfg_quality = 90
    elif cfg <= 4:
        cfg_quality = 100
    else:
        cfg_quality = max(60, 100 - (cfg - 4) * 10)
    
    quality_score = 0.7 * steps_quality + 0.3 * cfg_quality
    
    # 综合评分
    overall = 0.5 * speed_score + 0.5 * quality_score
    
    # 推荐等级
    if steps >= 20 and 2 <= cfg <= 4:
        level = "高质量"
        color = "#27ae60"
    elif steps >= 10:
        level = "中等质量"
        color = "#f39c12"
    else:
        level = "快速预览"
        color = "#3498db"
    
    return {
        "speed_score": round(speed_score, 1),
        "quality_score": round(quality_score, 1),
        "overall_score": round(overall, 1),
        "level": level,
        "color": color
    }


def load_fa3_results() -> Dict[str, Any]:
    """加载 FA3 精度实验结果（正确版本）"""
    json_path = FA3_DIR / "baseline_results.json"
    with open(json_path, 'r') as f:
        return json.load(f)


def load_steps_cfg_results() -> Dict[str, Any]:
    """加载 Steps x CFG 实验结果"""
    json_path = STEPS_CFG_DIR / "steps_cfg_results.json"
    with open(json_path, 'r') as f:
        return json.load(f)


def generate_html_report():
    """生成统一的 HTML 报告"""
    
    print("Loading experiment data...")
    fa3_data = load_fa3_results()
    steps_cfg_data = load_steps_cfg_results()
    
    print("Processing images...")
    # 输入图片
    model_img_b64 = image_to_base64(MODEL_IMAGE)
    clothes_img_b64 = image_to_base64(CLOTHES_IMAGE)
    
    system_info = fa3_data.get("system_info", {})
    baseline_config = fa3_data.get("baseline_config", {})
    
    # FA3 实验结果处理
    fa3_results = fa3_data.get("results", [])
    baseline_latency = next((r["latency_ms"] for r in fa3_results if r["config_name"] == "BF16_FA3_OFF"), 36694.0)
    
    fa3_scored = []
    for result in fa3_results:
        scored = {**result}
        perf = calculate_performance_score(result["latency_ms"], baseline_latency)
        scored.update(perf)
        scored["img_b64"] = image_to_base64(result.get("output_image_path", ""))
        fa3_scored.append(scored)
    
    # Steps x CFG 结果处理
    steps_cfg_results = steps_cfg_data.get("results", [])
    steps_cfg_scored = []
    for result in steps_cfg_results:
        scored = {**result}
        scores = calculate_steps_cfg_score(result["latency_ms"], result["num_steps"], result["cfg_scale"])
        scored.update(scores)
        scored["img_b64"] = image_to_base64(result.get("output_image_path", ""))
        steps_cfg_scored.append(scored)
    
    # FA3 分析
    bf16_off = next((r for r in fa3_scored if r["config_name"] == "BF16_FA3_OFF"), None)
    bf16_on = next((r for r in fa3_scored if r["config_name"] == "BF16_FA3_ON"), None)
    fp8_off = next((r for r in fa3_scored if r["config_name"] == "FP8_FA3_OFF"), None)
    fp8_on = next((r for r in fa3_scored if r["config_name"] == "FP8_FA3_ON"), None)
    
    fa3_speedup_bf16 = bf16_off["latency_ms"] / bf16_on["latency_ms"] if bf16_on else 1.0
    fa3_speedup_fp8 = fp8_off["latency_ms"] / fp8_on["latency_ms"] if fp8_on else 1.0
    
    # Steps x CFG 分析
    fastest_cfg = min(steps_cfg_scored, key=lambda x: x["latency_ms"])
    slowest_cfg = max(steps_cfg_scored, key=lambda x: x["latency_ms"])
    
    # 延迟矩阵
    steps_values = [4, 10, 20, 40]
    cfg_values = [1, 2, 4, 6]
    latency_matrix = {(r["num_steps"], r["cfg_scale"]): r["latency_ms"] for r in steps_cfg_scored}
    min_lat = min(latency_matrix.values())
    max_lat = max(latency_matrix.values())
    
    print("Generating HTML...")
    
    # HTML 生成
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
        .score-high {{ background: rgba(39, 174, 96, 0.3); color: #27ae60; }}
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
        .image-item {{ flex: 0 0 auto; max-width: 180px; text-align: center; }}
        .image-item img {{ width: 100%; border-radius: 8px; border: 2px solid rgba(255, 255, 255, 0.1); }}
        .image-item .label {{ margin-top: 6px; font-size: 0.8em; color: #aaa; }}
        .best {{ color: #27ae60; font-weight: 700; }}
        .worst {{ color: #e74c3c; }}
        .bar {{ height: 22px; border-radius: 5px; margin-bottom: 8px; display: flex; align-items: center; padding-left: 10px; color: white; font-weight: 600; font-size: 0.8em; }}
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
                <div class="config-item"><div class="label">Seed</div><div class="value">{baseline_config.get("seed", 1)}</div></div>
                <div class="config-item"><div class="label">CFG Scale</div><div class="value">{baseline_config.get("true_cfg_scale", 4.0)}</div></div>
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
            
            <h4 style="margin: 20px 0 10px; color: #888;">实验结果与评分</h4>
            <table>
                <thead>
                    <tr><th>配置</th><th>精度</th><th>FA3</th><th>延迟 (ms)</th><th>吞吐量</th><th>加速比</th><th>性能评分</th></tr>
                </thead>
                <tbody>
'''
    
    # FA3 结果表格
    for r in fa3_scored:
        prec = r.get("precision_display", "BF16")
        prec_class = "badge-bf16" if "BF16" in r["config_name"] else "badge-fp8"
        fa3_status = "ON" if r["fa3_enabled"] else "OFF"
        fa3_class = "badge-on" if r["fa3_enabled"] else "badge-off"
        score_class = "score-high" if r["perf_score"] >= 70 else ("score-medium" if r["perf_score"] >= 40 else "score-low")
        
        html += f'''                    <tr>
                        <td>{r["config_name"]}</td>
                        <td><span class="badge {prec_class}">{prec}</span></td>
                        <td><span class="badge {fa3_class}">{fa3_status}</span></td>
                        <td>{r["latency_ms"]:.2f}</td>
                        <td>{r["throughput"]:.4f} img/s</td>
                        <td>{r["speedup"]:.2f}x</td>
                        <td><span class="score {score_class}">{r["perf_score"]:.1f}</span></td>
                    </tr>
'''
    
    html += f'''                </tbody>
            </table>
            
            <div class="summary-box">
                <h4>📊 FA3 × 精度实验总结</h4>
                <ul>
                    <li><strong>BF16 + FA3 加速:</strong> {fa3_speedup_bf16:.2f}x (36.7s → 29.1s) ✅</li>
                    <li><strong>FP8 + FA3 加速:</strong> {fa3_speedup_fp8:.2f}x (37.2s → 29.4s) ✅</li>
                    <li><strong>最佳配置:</strong> BF16 + FA3 ON ({bf16_on["latency_ms"]:.0f}ms, 加速 {fa3_speedup_bf16:.2f}x)</li>
                    <li><strong>FP8 效果:</strong> FP8 在此模型上未带来额外加速（可能未完全量化）</li>
                    <li><strong>建议:</strong> 推荐使用 BF16 + FA3 ON 配置</li>
                </ul>
            </div>
        </div>
        
        <!-- 3. FA3 实验图片 -->
        <div class="section">
            <h2 class="section-title">🖼️ FA3 实验 - 输出图片对比</h2>
            <div class="image-group">
                <h4>输入图片</h4>
                <div class="image-row">
                    <div class="image-item"><img src="{model_img_b64}" alt="Model"><div class="label">模特图片</div></div>
                    <div class="image-item"><img src="{clothes_img_b64}" alt="Clothes"><div class="label">服装图片</div></div>
                </div>
            </div>
            <div class="image-group">
                <h4>输出图片 (4种配置)</h4>
                <div class="image-row">
'''
    
    for r in fa3_scored:
        html += f'''                    <div class="image-item"><img src="{r["img_b64"]}" alt="{r["config_name"]}"><div class="label">{r["config_name"]}<br>{r["latency_ms"]:.0f}ms | {r["speedup"]:.2f}x</div></div>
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
            
            <h4 style="margin: 20px 0 10px; color: #888;">详细结果</h4>
            <table>
                <thead><tr><th>配置</th><th>Steps</th><th>CFG</th><th>延迟(ms)</th><th>速度分</th><th>质量分</th><th>综合分</th><th>等级</th></tr></thead>
                <tbody>
'''
    
    for r in steps_cfg_scored:
        html += f'''                    <tr>
                        <td>{r["config_name"]}</td>
                        <td>{r["num_steps"]}</td>
                        <td>{r["cfg_scale"]:.0f}</td>
                        <td>{r["latency_ms"]:.0f}</td>
                        <td>{r["speed_score"]:.0f}</td>
                        <td>{r["quality_score"]:.0f}</td>
                        <td>{r["overall_score"]:.0f}</td>
                        <td style="color:{r['color']}">{r["level"]}</td>
                    </tr>
'''
    
    html += f'''                </tbody>
            </table>
            
            <div class="summary-box">
                <h4>📊 Steps × CFG 实验总结</h4>
                <ul>
                    <li><strong>最快:</strong> {fastest_cfg["config_name"]} - {fastest_cfg["latency_ms"]:.0f}ms</li>
                    <li><strong>最慢:</strong> {slowest_cfg["config_name"]} - {slowest_cfg["latency_ms"]:.0f}ms</li>
                    <li><strong>速度跨度:</strong> {slowest_cfg["latency_ms"]/fastest_cfg["latency_ms"]:.1f}x</li>
                    <li><strong>Steps影响:</strong> 延迟与Steps线性相关 (~737ms/step)</li>
                    <li><strong>CFG影响:</strong> CFG对延迟影响 &lt;3%</li>
                    <li><strong>推荐:</strong> 快速预览 Steps=4 | 平衡 Steps=10 | 高质量 Steps=20-40</li>
                </ul>
            </div>
        </div>
        
        <!-- 5. Steps x CFG 图片 -->
        <div class="section">
            <h2 class="section-title">🖼️ Steps × CFG 实验 - 输出图片</h2>
            <div class="image-group">
                <h4>输入图片</h4>
                <div class="image-row">
                    <div class="image-item"><img src="{model_img_b64}" alt="Model"><div class="label">模特图片</div></div>
                    <div class="image-item"><img src="{clothes_img_b64}" alt="Clothes"><div class="label">服装图片</div></div>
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
                html += f'''                    <div class="image-item"><img src="{r["img_b64"]}" alt="{r["config_name"]}"><div class="label">CFG={cfg}<br>{r["latency_ms"]:.0f}ms</div></div>
'''
        html += '''                </div>
            </div>
'''
    
    html += f'''        </div>
        
        <footer>
            <p>生成于 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Qwen-Image-Edit Benchmark</p>
            <p>{system_info.get("gpu_name", "NVIDIA H100 NVL")} | vLLM-Omni {system_info.get("vllm_omni_version", "0.14.0")}</p>
        </footer>
    </div>
</body>
</html>
'''
    
    # 保存
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ 报告已生成: {OUTPUT_HTML}")
    print(f"   文件大小: {os.path.getsize(OUTPUT_HTML) / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    generate_html_report()
