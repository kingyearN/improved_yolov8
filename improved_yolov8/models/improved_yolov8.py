import os
import sys
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

# ========== 自动获取项目根路径 ==========
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ## PROJECT_ROOT = r"D:\PyProjecrs\improved_yolov8"
sys.path.append(PROJECT_ROOT)

def parse_device(device_str: str = "auto") -> torch.device:
    """
    核心修复：解析设备字符串为合法的torch.device对象
    解决 "auto" 传入torch.device()导致的RuntimeError
    """
    # 处理auto逻辑：自动选择cuda/cpu
    if device_str.lower() == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    # 验证设备可用性（指定cuda但无GPU时降级为cpu）
    try:
        device = torch.device(device_str)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用，自动降级为CPU")
    except (RuntimeError, ValueError):
        device = torch.device("cpu")
    return device

# 核心修复：兼容不同版本的C2f导入路径
def get_c2f_module():
    """获取C2f模块（兼容ultralytics 8.0.18版本）"""
    try:
        from ultralytics.nn.modules import C2f
        return C2f
    except ImportError as e:
        raise ImportError(
            f"C2f模块导入失败！\n"
            f"错误：{e}\n"
            f"修复：pip install --force-reinstall ultralytics==8.0.18"
        )

# 导入自定义模块
from models.sc_conv import SCConv
from models.sk_attention import SKAttention

def build_improved_yolov8(device='auto'):
    """构建改进YOLOv8模型（修复device解析+models导入错误）"""
    WEIGHTS_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "yolov8n.pt"))
    
    # 校验权重
    if not os.path.exists(WEIGHTS_ABS_PATH):
        raise FileNotFoundError(f"权重文件不存在：{WEIGHTS_ABS_PATH}")
    file_size_mb = os.path.getsize(WEIGHTS_ABS_PATH) / 1024 / 1024
    if file_size_mb < 6.0:
        raise ValueError(f"权重文件损坏（大小：{file_size_mb:.2f}MB）")
    
    # 核心：仅导入YOLO类，不访问ultralytics.models
    from ultralytics import YOLO
    model = YOLO(WEIGHTS_ABS_PATH)
    if model is None:
        raise RuntimeError("基础YOLO模型加载返回None！")
    
    # 修复：先解析device为合法对象，再传入model.to()
    parsed_device = parse_device(device)
    model = model.to(parsed_device)
    
    # 获取C2f模块（兼容ultralytics 8.0.18）
    C2f = get_c2f_module()
    
    # 替换C2f为SCConv（创新点1）
    backbone = model.model.model
    for i, module in enumerate(backbone):
        if isinstance(module, C2f):
            new_m = nn.ModuleList([SCConv(module.c, module.c) for _ in range(module.n)])
            module.m = new_m
            print(f"✅ 替换第{i}层C2f为SCConv")
    
    # 嵌入SKAttention（创新点2）
    for i, module in enumerate(backbone):
        if hasattr(module, 'cv2') and isinstance(module.cv2, nn.ModuleList):
            for j, pan_conv in enumerate(module.cv2):
                if isinstance(pan_conv, nn.Conv2d):
                    in_ch = pan_conv.out_channels
                    new_module = nn.Sequential(pan_conv, SKAttention(in_ch))
                    module.cv2[j] = new_module
            break
    
    # 校验train方法
    if not hasattr(model, "train"):
        raise AttributeError("改进后模型丢失train方法！")
    print("✅ 改进YOLOv8模型构建成功（兼容ultralytics 8.0.18）")
    return model

if __name__ == "__main__":
    try:
        model = build_improved_yolov8(device='auto')  # 测试auto解析
        print("🎉 改进模型加载测试成功！")
    except Exception as e:
        print(f"❌ 改进模型加载失败：{e}")
        import traceback
        traceback.print_exc()