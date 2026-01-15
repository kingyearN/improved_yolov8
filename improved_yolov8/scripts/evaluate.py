import os
import sys
import torch
import warnings
warnings.filterwarnings('ignore')

# ========== 唯一需要修改的根路径 ==========
PROJECT_ROOT = r"D:\PyProjecrs\improved_yolov8"
sys.path.append(PROJECT_ROOT)  # 添加项目根路径

# 禁用Sentry
os.environ["SENTRY_OPT_OUT"] = "1"
DEVICE = "auto"  # 改为auto，自动解析

# ========== 全绝对路径定义（无需修改） ==========
MODEL_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "runs/train/baseline_yolov8n/weights/best.pt"))
CONFIG_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "configs/voc_config.yaml"))

# 导入device解析函数
from models.improved_yolov8 import parse_device

def evaluate_model():
    """评估训练好的模型（全绝对路径+device解析）"""
    # 校验文件（全绝对路径）
    if not os.path.exists(MODEL_ABS_PATH):
        print(f"❌ 模型文件不存在：{MODEL_ABS_PATH}")
        print(f"💡 先运行 scripts/train.py 训练模型，保存路径：{os.path.dirname(MODEL_ABS_PATH)}")
        sys.exit(1)
    if not os.path.exists(CONFIG_ABS_PATH):
        print(f"❌ 配置文件不存在：{CONFIG_ABS_PATH}")
        sys.exit(1)
    
    # 解析device
    parsed_device = parse_device(DEVICE)
    device_str = str(parsed_device).replace("cuda:", "") if parsed_device.type == "cuda" else "cpu"
    
    # 加载模型（全绝对路径）
    print(f"📌 加载模型：{MODEL_ABS_PATH}（使用设备：{parsed_device}）")
    from ultralytics import YOLO
    model = YOLO(MODEL_ABS_PATH).to(parsed_device)
    
    # 评估模型（全绝对路径）
    print("="*50)
    print("开始评估模型（Win11全绝对路径版）")
    print("="*50)
    results = model.val(data=CONFIG_ABS_PATH, device=device_str, verbose=False)
    
    # 计算并保存指标（全绝对路径）
    from utils.metrics_utils import calculate_metrics
    calculate_metrics(results)
    print("✅ 模型评估完成！")

if __name__ == "__main__":
    evaluate_model()