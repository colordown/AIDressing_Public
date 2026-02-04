"""
完整实验套件运行器
==================
一键运行所有对比实验并生成综合报告
"""

import os
import sys
import time
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import yaml

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('experiment_run.log')
    ]
)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """实验套件运行器"""
    
    def __init__(self, config_path: str = "config/experiment_config.yaml"):
        self.config_path = config_path
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.output_dir = Path(self.config['global']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_results = {}
        self.start_time = None
        self.run_mode = "both"  # 默认运行模式
        
    def check_environment(self) -> Dict[str, Any]:
        """检查运行环境"""
        logger.info("Checking environment...")
        
        env_info = {
            'python_version': sys.version,
            'cuda_available': False,
            'gpu_name': None,
            'gpu_memory_gb': None,
            'vllm_version': None,
            'torch_version': None,
        }
        
        try:
            import torch
            env_info['torch_version'] = torch.__version__
            env_info['cuda_available'] = torch.cuda.is_available()
            
            if env_info['cuda_available']:
                env_info['gpu_name'] = torch.cuda.get_device_name(0)
                env_info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1e9
        except ImportError:
            logger.warning("PyTorch not installed")
        
        try:
            import vllm
            env_info['vllm_version'] = vllm.__version__
        except ImportError:
            logger.warning("vLLM not installed")
        
        # 保存环境信息
        env_path = self.output_dir / "environment_info.json"
        with open(env_path, 'w') as f:
            json.dump(env_info, f, indent=2, default=str)
        
        logger.info(f"Environment info saved to {env_path}")
        return env_info
    
    def run_experiment(
        self,
        experiment_name: str,
        experiment_module: str
    ) -> Dict[str, Any]:
        """运行单个实验"""
        logger.info(f"=" * 60)
        logger.info(f"Running experiment: {experiment_name} (mode: {self.run_mode})")
        logger.info(f"=" * 60)
        
        start_time = time.time()
        result = {
            'name': experiment_name,
            'status': 'pending',
            'start_time': datetime.now().isoformat(),
            'duration_sec': 0,
            'error': None,
            'mode': self.run_mode,
        }
        
        try:
            # 动态导入实验模块
            module = __import__(experiment_module)
            
            # 统一使用 run_experiments() 方法
            experiment_class = None
            if experiment_name == 'precision_fa3' and hasattr(module, 'PrecisionFA3Experiment'):
                experiment_class = module.PrecisionFA3Experiment
            elif experiment_name == 'cache' and hasattr(module, 'CacheExperiment'):
                experiment_class = module.CacheExperiment
            elif experiment_name == 'ulysses' and hasattr(module, 'UlyssesExperiment'):
                experiment_class = module.UlyssesExperiment
            elif experiment_name == 'cfg' and hasattr(module, 'CFGExperiment'):
                experiment_class = module.CFGExperiment
            
            if experiment_class:
                exp = experiment_class(self.config_path)
                exp.run_experiments()
            elif hasattr(module, 'main'):
                module.main()
            
            result['status'] = 'completed'
            
        except Exception as e:
            logger.error(f"Experiment {experiment_name} failed: {e}")
            result['status'] = 'failed'
            result['error'] = str(e)
        
        result['duration_sec'] = time.time() - start_time
        result['end_time'] = datetime.now().isoformat()
        
        return result
    
    def run_all_experiments(self, experiments: List[str] = None):
        """运行所有实验"""
        
        self.start_time = time.time()
        
        # 检查环境
        env_info = self.check_environment()
        
        if not env_info['cuda_available']:
            logger.error("CUDA not available! Experiments require GPU.")
            return
        
        # 定义实验列表
        all_experiments = {
            'precision_fa3': {
                'module': 'run_precision_fa3_experiment',
                'config_key': 'experiment_precision_fa3',
            },
            'cache': {
                'module': 'run_cache_experiment',
                'config_key': 'experiment_cache',
            },
            'ulysses': {
                'module': 'run_ulysses_experiment',
                'config_key': 'experiment_ulysses',
            },
            'cfg': {
                'module': 'run_cfg_experiment',
                'config_key': 'experiment_cfg',
            },
        }
        
        # 选择要运行的实验
        if experiments is None:
            experiments = list(all_experiments.keys())
        
        # 运行实验
        for exp_name in experiments:
            if exp_name not in all_experiments:
                logger.warning(f"Unknown experiment: {exp_name}")
                continue
            
            exp_info = all_experiments[exp_name]
            
            # 检查是否启用
            if not self.config.get(exp_info['config_key'], {}).get('enabled', True):
                logger.info(f"Experiment {exp_name} is disabled, skipping")
                continue
            
            result = self.run_experiment(exp_name, exp_info['module'])
            self.experiment_results[exp_name] = result
        
        # 生成综合报告
        self.generate_summary_report()
    
    def generate_summary_report(self):
        """生成综合报告"""
        
        total_duration = time.time() - self.start_time
        
        report = {
            'run_id': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'total_duration_sec': total_duration,
            'experiments': self.experiment_results,
            'summary': {
                'total': len(self.experiment_results),
                'completed': sum(1 for r in self.experiment_results.values() if r['status'] == 'completed'),
                'failed': sum(1 for r in self.experiment_results.values() if r['status'] == 'failed'),
            }
        }
        
        # 保存 JSON 报告
        json_path = self.output_dir / "experiment_summary.json"
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # 生成 HTML 报告
        self._generate_html_report(report)
        
        # 打印总结
        logger.info("=" * 60)
        logger.info("EXPERIMENT SUITE COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Total duration: {total_duration/60:.1f} minutes")
        logger.info(f"Experiments completed: {report['summary']['completed']}/{report['summary']['total']}")
        logger.info(f"Reports saved to: {self.output_dir}")
    
    def _generate_html_report(self, report: Dict):
        """生成 HTML 报告"""
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Experiment Results - {report['run_id']}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        .summary {{
            display: flex;
            gap: 20px;
            margin: 20px 0;
        }}
        .summary-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            flex: 1;
            text-align: center;
        }}
        .summary-card h3 {{
            margin: 0;
            color: #666;
            font-size: 14px;
        }}
        .summary-card .value {{
            font-size: 36px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .completed .value {{ color: #4CAF50; }}
        .failed .value {{ color: #f44336; }}
        .total .value {{ color: #2196F3; }}
        .duration .value {{ color: #FF9800; }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .status-completed {{
            color: #4CAF50;
            font-weight: bold;
        }}
        .status-failed {{
            color: #f44336;
            font-weight: bold;
        }}
        
        .experiment-section {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        
        img {{
            max-width: 100%;
            margin: 10px 0;
        }}
    </style>
</head>
<body>
    <h1>🧪 Qwen-Image-Edit 对比实验报告</h1>
    <p>运行 ID: {report['run_id']}</p>
    
    <div class="summary">
        <div class="summary-card total">
            <h3>总实验数</h3>
            <div class="value">{report['summary']['total']}</div>
        </div>
        <div class="summary-card completed">
            <h3>完成</h3>
            <div class="value">{report['summary']['completed']}</div>
        </div>
        <div class="summary-card failed">
            <h3>失败</h3>
            <div class="value">{report['summary']['failed']}</div>
        </div>
        <div class="summary-card duration">
            <h3>总耗时</h3>
            <div class="value">{report['total_duration_sec']/60:.1f}m</div>
        </div>
    </div>
    
    <h2>📊 实验结果汇总</h2>
    <table>
        <tr>
            <th>实验名称</th>
            <th>状态</th>
            <th>开始时间</th>
            <th>耗时</th>
            <th>备注</th>
        </tr>
"""
        
        for name, result in report['experiments'].items():
            status_class = f"status-{result['status']}"
            error_msg = result.get('error', '-') or '-'
            
            html_content += f"""
        <tr>
            <td>{name}</td>
            <td class="{status_class}">{result['status'].upper()}</td>
            <td>{result['start_time']}</td>
            <td>{result['duration_sec']:.1f}s</td>
            <td>{error_msg}</td>
        </tr>
"""
        
        html_content += """
    </table>
    
    <h2>📈 实验详情</h2>
"""
        
        # 添加各实验的图表
        experiment_plots = {
            'precision_fa3': 'precision_fa3/precision_fa3_comparison.png',
            'cache': 'cache/cache_comparison.png',
            'ulysses': 'ulysses/ulysses_analysis.png',
            'cfg': 'cfg/cfg_analysis.png',
        }
        
        for exp_name, plot_path in experiment_plots.items():
            if exp_name in report['experiments']:
                html_content += f"""
    <div class="experiment-section">
        <h3>{exp_name.upper()} 实验结果</h3>
        <img src="{plot_path}" alt="{exp_name} results">
    </div>
"""
        
        html_content += """
    <footer>
        <p>Generated at: """ + datetime.now().isoformat() + """</p>
    </footer>
</body>
</html>
"""
        
        html_path = self.output_dir / "final_report.html"
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"HTML report saved to {html_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Run all Qwen-Image-Edit experiments"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/experiment_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs='+',
        choices=['precision_fa3', 'cache', 'ulysses', 'cfg'],
        help="Specific experiments to run (default: all)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["simulated", "real", "both"],
        help="Experiment mode: simulated (fast baseline), real (actual model), or both"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only check environment without running experiments"
    )
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(args.config)
    
    if args.dry_run:
        env_info = runner.check_environment()
        print("\n" + "=" * 40)
        print("Environment Check Results")
        print("=" * 40)
        for k, v in env_info.items():
            print(f"  {k}: {v}")
    else:
        # 设置运行模式 (新增)
        runner.run_mode = args.mode
        runner.run_all_experiments(args.experiments)


if __name__ == "__main__":
    main()
