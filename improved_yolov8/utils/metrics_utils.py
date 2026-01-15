import os
import json
import torch
import numpy as np
from thop import profile, clever_format

# ========== 自动获取项目根路径 ==========
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def calculate_metrics(results, save_dir="experiment_results"):
    """计算论文所需实验指标（mAP/FPS/Params/FLOPs）"""
    # 保存目录
    SAVE_PATH = os.path.join(PROJECT_ROOT, save_dir)
    os.makedirs(SAVE_PATH, exist_ok=True)
    
    # 核心评估指标
    metrics = {
        "mAP@0.5": round(results.box.map50 * 100, 1),
        "mAP@0.5:0.95": round(results.box.map * 100, 1),
        "Precision": round(results.box.mp * 100, 1),
        "Recall": round(results.box.mr * 100, 1),
        "FPS": round(1000 / results.speed['inference'], 0) if 'inference' in results.speed else 0
    }
    
    # 计算参数量和FLOPs
    model = results.model
    device = next(model.parameters()).device
    
    # 参数量
    params = sum(p.numel() for p in model.parameters()) / 1e6
    metrics["Params(M)"] = round(params, 1)
    
    # FLOPs计算（CPU/GPU兼容）
    try:
        dummy_input = torch.randn(1, 3, 640, 640).to(device)
        flops, _ = profile(model.model, inputs=(dummy_input,), verbose=False)
        metrics["FLOPs(G)"] = round(flops / 1e9, 1)
    except Exception:
        metrics["FLOPs(G)"] = "计算失败（建议使用GPU）"
    
    # 保存结果（JSON格式）
    metrics_file = os.path.join(SAVE_PATH, "metrics.json")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    
    # 打印结果
    print("="*50)
    print("📊 实验指标结果：")
    for k, v in metrics.items():
        print(f"   {k}: {v}")
    print(f"📌 指标保存路径：{metrics_file}")
    print("="*50)
    
    return metrics

def ablation_experiment_report(ablation_results, save_dir="experiment_results"):
    """生成消融实验报告（Markdown格式）"""
    SAVE_PATH = os.path.join(PROJECT_ROOT, save_dir)
    os.makedirs(SAVE_PATH, exist_ok=True)
    
    # 构建消融实验表格
    table_header = """| 实验分组 | mAP@0.5(%) | mAP@0.5:0.95(%) | Precision(%) | Recall(%) | FPS | Params(M) | FLOPs(G) |
|----------|------------|-----------------|--------------|-----------|-----|-----------|----------|
"""
    table_body = ""
    for name, metrics in ablation_results.items():
        table_body += (
            f"| {name} | {metrics['mAP@0.5']} | {metrics['mAP@0.5:0.95']} | "
            f"{metrics['Precision']} | {metrics['Recall']} | {metrics['FPS']} | "
            f"{metrics['Params(M)']} | {metrics['FLOPs(G)']} |\n"
        )
    
    # 保存报告
    report_file = os.path.join(SAVE_PATH, "ablation_experiment.md")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 改进YOLOv8消融实验结果\n")
        f.write("## 实验环境：Windows 11 + PyTorch 2.0.1 + CPU/GPU\n")
        f.write(table_header + table_body)
    
    print(f"✅ 消融实验报告已保存：{report_file}")
    return report_file