"""
Qwen-Image-Edit-2511 模型测试脚本
=================================
验证模型是否正确加载并能够运行推理
"""

import os
import sys
import time
import torch
from pathlib import Path
from PIL import Image
import numpy as np

# 设置环境变量 - 使用 /data 缓存目录（NVMe 磁盘）
HF_CACHE_DIR = os.environ.get('HF_HOME', '/data/huggingface_cache')
os.environ['HF_HOME'] = HF_CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = HF_CACHE_DIR
os.environ['HF_HUB_CACHE'] = f'{HF_CACHE_DIR}/hub'


def check_environment():
    """检查运行环境"""
    print("=" * 60)
    print("环境检查")
    print("=" * 60)
    
    # Python 版本
    print(f"Python 版本: {sys.version}")
    
    # PyTorch 版本
    print(f"PyTorch 版本: {torch.__version__}")
    
    # CUDA 状态
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"    显存: {props.total_memory / 1e9:.1f} GB")
            print(f"    计算能力: {props.major}.{props.minor}")
    
    # 检查 Diffusers
    try:
        import diffusers
        print(f"Diffusers 版本: {diffusers.__version__}")
    except ImportError:
        print("错误: Diffusers 未安装")
        return False
    
    # 检查 QwenImageEditPlusPipeline
    try:
        from diffusers import QwenImageEditPlusPipeline
        print("QwenImageEditPlusPipeline: 可用 ✓")
    except ImportError:
        print("错误: QwenImageEditPlusPipeline 不可用")
        print("请安装最新版 Diffusers:")
        print("  pip install git+https://github.com/huggingface/diffusers")
        return False
    
    return True


def load_model(model_path: str = "Qwen/Qwen-Image-Edit-2511"):
    """加载模型"""
    print("\n" + "=" * 60)
    print("加载模型")
    print("=" * 60)
    
    from diffusers import QwenImageEditPlusPipeline
    
    print(f"模型路径: {model_path}")
    print("加载中... (首次加载可能需要较长时间)")
    
    start_time = time.time()
    
    # 检查本地缓存路径
    cache_dir = os.environ.get('HF_HOME', '/data/huggingface_cache')
    local_cache_path = Path(f"{cache_dir}/models--Qwen--Qwen-Image-Edit-2511")
    if local_cache_path.exists():
        print(f"发现本地缓存: {local_cache_path}")
    
    # 加载模型
    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    )
    
    load_time = time.time() - start_time
    print(f"模型加载完成! 耗时: {load_time:.1f}s")
    
    # 移动到 GPU
    print("移动到 GPU...")
    pipeline.to('cuda')
    
    # 显存使用情况
    memory_used = torch.cuda.memory_allocated() / 1e9
    memory_reserved = torch.cuda.memory_reserved() / 1e9
    print(f"显存使用: {memory_used:.1f} GB (已分配) / {memory_reserved:.1f} GB (已预留)")
    
    return pipeline


def create_test_image(size: tuple = (512, 512)) -> Image.Image:
    """创建测试图像"""
    # 创建一个简单的测试图像
    img_array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    
    # 添加一些颜色区域
    img_array[:size[1]//2, :size[0]//2] = [255, 200, 200]  # 左上 - 粉色
    img_array[:size[1]//2, size[0]//2:] = [200, 255, 200]  # 右上 - 绿色
    img_array[size[1]//2:, :size[0]//2] = [200, 200, 255]  # 左下 - 蓝色
    img_array[size[1]//2:, size[0]//2:] = [255, 255, 200]  # 右下 - 黄色
    
    return Image.fromarray(img_array)


def run_inference_test(pipeline, save_dir: str = "test_outputs"):
    """运行推理测试"""
    print("\n" + "=" * 60)
    print("运行推理测试")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建测试图像
    test_image = create_test_image((512, 512))
    test_image.save(output_dir / "input_test.png")
    print(f"输入图像保存到: {output_dir / 'input_test.png'}")
    
    # 测试用例
    test_cases = [
        {
            "prompt": "Transform this into a sunset landscape with mountains",
            "name": "landscape"
        },
        {
            "prompt": "Add a cartoon cat sitting in the center",
            "name": "add_cat"
        },
        {
            "prompt": "Make it look like a watercolor painting",
            "name": "watercolor"
        }
    ]
    
    for i, test in enumerate(test_cases):
        print(f"\n测试 {i+1}/{len(test_cases)}: {test['name']}")
        print(f"  Prompt: {test['prompt']}")
        
        try:
            start_time = time.time()
            
            # 配置推理参数
            inputs = {
                "image": [test_image],
                "prompt": test['prompt'],
                "generator": torch.manual_seed(42),
                "true_cfg_scale": 4.0,
                "negative_prompt": " ",
                "num_inference_steps": 20,  # 测试时使用较少步数
                "guidance_scale": 1.0,
                "num_images_per_prompt": 1,
            }
            
            # 运行推理
            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
            
            inference_time = time.time() - start_time
            
            # 保存输出
            output_path = output_dir / f"output_{test['name']}.png"
            output_image.save(output_path)
            
            print(f"  ✓ 成功! 耗时: {inference_time:.1f}s")
            print(f"  输出保存到: {output_path}")
            
        except Exception as e:
            print(f"  ✗ 失败: {e}")
    
    print(f"\n所有测试输出保存在: {output_dir}")


def run_virtual_tryon_test(pipeline, save_dir: str = "test_outputs"):
    """运行虚拟试穿测试"""
    print("\n" + "=" * 60)
    print("虚拟试穿测试")
    print("=" * 60)
    
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 检查是否有真实测试图片
    model_images_dir = Path("../virtual_tryon_pictures/photos/models")
    clothes_images_dir = Path("../virtual_tryon_pictures/photos/clothes")
    
    if not model_images_dir.exists() or not clothes_images_dir.exists():
        print("未找到虚拟试穿测试图片，跳过此测试")
        print(f"  期望模型图片目录: {model_images_dir}")
        print(f"  期望服装图片目录: {clothes_images_dir}")
        return
    
    # 找到测试图片
    model_images = list(model_images_dir.glob("*.jpg")) + list(model_images_dir.glob("*.png"))
    clothes_images = list(clothes_images_dir.glob("**/*.jpg")) + list(clothes_images_dir.glob("**/*.png"))
    
    if not model_images or not clothes_images:
        print("测试图片目录为空，跳过测试")
        return
    
    # 使用第一张图片进行测试
    model_image = Image.open(model_images[0]).convert("RGB")
    clothes_image = Image.open(clothes_images[0]).convert("RGB")
    
    print(f"模型图片: {model_images[0]}")
    print(f"服装图片: {clothes_images[0]}")
    
    # 虚拟试穿 prompt
    prompt = "Virtual try-on: Put this clothing on the person, maintaining their pose, body shape, and face. The clothing should fit naturally."
    
    try:
        start_time = time.time()
        
        inputs = {
            "image": [model_image, clothes_image],
            "prompt": prompt,
            "generator": torch.manual_seed(42),
            "true_cfg_scale": 4.0,
            "negative_prompt": "distorted, blurry, low quality",
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        }
        
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_image = output.images[0]
        
        inference_time = time.time() - start_time
        
        output_path = output_dir / "virtual_tryon_test.png"
        output_image.save(output_path)
        
        print(f"✓ 虚拟试穿测试成功! 耗时: {inference_time:.1f}s")
        print(f"输出保存到: {output_path}")
        
    except Exception as e:
        print(f"✗ 虚拟试穿测试失败: {e}")


def print_summary():
    """打印总结"""
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    memory_used = torch.cuda.memory_allocated() / 1e9
    memory_reserved = torch.cuda.memory_reserved() / 1e9
    
    print(f"最终显存使用: {memory_used:.1f} GB")
    print(f"最终显存预留: {memory_reserved:.1f} GB")
    
    print("\n模型已准备就绪，可以开始运行实验!")
    print("\n下一步:")
    print("  1. 配置实验参数: experiments/config/experiment_config.yaml")
    print("  2. 运行实验: python run_all_experiments.py")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("Qwen-Image-Edit-2511 虚拟试穿测试")
    print("=" * 60 + "\n")
    
    # 1. 检查环境
    if not check_environment():
        print("\n环境检查失败，请安装必要的依赖")
        return
    
    # 2. 加载模型
    try:
        pipeline = load_model()
    except Exception as e:
        print(f"\n模型加载失败: {e}")
        return
    
    # 3. 运行虚拟试穿测试
    try:
        run_virtual_tryon_test(pipeline)
    except Exception as e:
        print(f"\n虚拟试穿测试失败: {e}")
    
    # 4. 打印总结
    print_summary()
    
    # 清理
    del pipeline
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
