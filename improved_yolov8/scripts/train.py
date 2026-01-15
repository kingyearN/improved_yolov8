import os
import sys
import torch
import warnings
import yaml
import shutil
warnings.filterwarnings('ignore')

# ========== 唯一需要修改的根路径 ==========
PROJECT_ROOT = r"D:\PyProjecrs\improved_yolov8"
    ## PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 自动获取项目根
sys.path.append(PROJECT_ROOT)

# ========== 环境配置 ==========
os.environ["SENTRY_OPT_OUT"] = "1"
os.environ["ULTRALYTICS_DISABLE_SENTRY"] = "1"
os.environ["YOLO_VERBOSE"] = "0"
DEVICE = 'auto'  # 改为auto，自动解析

# ========== 全绝对路径定义 ==========
WEIGHTS_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "yolov8n.pt"))
CONFIG_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "configs/voc_config.yaml"))
TRAIN_SAVE_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "runs/train"))

# 导入device解析函数
from models.improved_yolov8 import parse_device

def check_and_fix_weights():
    """检查并修复权重文件（自动下载完整版本）"""
    # 1. 检查文件是否存在/完整
    weights_size_ok = False
    if os.path.exists(WEIGHTS_ABS_PATH):
        file_size = os.path.getsize(WEIGHTS_ABS_PATH)
        weights_size_ok = 6_500_000 < file_size < 6_600_000  # 6.2MB左右
        if not weights_size_ok:
            print(f"⚠️ 权重文件损坏（大小：{file_size/1024/1024:.2f}MB），删除并重新下载...")
            os.remove(WEIGHTS_ABS_PATH)
    
    # 2. 自动下载官方完整权重（兜底）
    if not os.path.exists(WEIGHTS_ABS_PATH) or not weights_size_ok:
        print(f"📥 自动下载官方yolov8n.pt到：{WEIGHTS_ABS_PATH}")
        try:
            from ultralytics import YOLO
            # 先加载官方模型（自动下载到缓存）
            temp_model = YOLO('yolov8n')  # 用别名让库自动下载完整模型
            # 复制缓存的权重到项目根目录
            cache_weights_path = temp_model.ckpt_path if hasattr(temp_model, 'ckpt_path') else temp_model.model.pt_path
            if os.path.exists(cache_weights_path):
                shutil.copy(cache_weights_path, WEIGHTS_ABS_PATH)
                print(f"✅ 官方权重下载完成：{WEIGHTS_ABS_PATH}")
            else:
                raise FileNotFoundError("缓存权重路径不存在")
        except Exception as e:
            raise RuntimeError(
                f"自动下载权重失败！\n"
                f"错误：{e}\n"
                f"手动下载地址：https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt\n"
                f"保存路径：{WEIGHTS_ABS_PATH}"
            )
    
    # 3. 校验Win文件权限
    try:
        with open(WEIGHTS_ABS_PATH, 'rb') as f:
            f.read(1024)  # 测试读取权限
        print(f"✅ 权重文件读取权限正常：{WEIGHTS_ABS_PATH}")
    except PermissionError:
        raise PermissionError(
            f"权重文件无读取权限！\n"
            f"路径：{WEIGHTS_ABS_PATH}\n"
            f"修复：右键文件→属性→安全→赋予当前用户读取权限"
        )
    return True

def load_valid_yolo_model():
    """加载YOLO模型"""
    # 先检查并修复权重文件
    check_and_fix_weights()
    
    # 验证ultralytics库
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics库未安装！执行：pip install ultralytics==8.0.18")
    
    # 核心修复：兼容两种加载方式（优先结构+权重，避免仅权重加载失败）
    try:
        # 方式1：先加载模型结构，再加载权重（推荐）
        model = YOLO('yolov8n.yaml')  # 加载空模型结构
        model = model.load(WEIGHTS_ABS_PATH)  # 单独加载权重（避免结构不匹配）
    except Exception as e1:
        print(f"⚠️ 方式1加载失败（{e1}），尝试方式2：直接加载权重+结构...")
        try:
            # 方式2：直接用官方别名（让库自动处理结构+权重）
            model = YOLO('yolov8n')  # 自动下载完整模型（结构+权重）
            # 保存到本地路径，统一后续逻辑
            shutil.copy(model.ckpt_path, WEIGHTS_ABS_PATH)
        except Exception as e2:
            raise RuntimeError(
                f"模型加载失败！\n"
                f"方式1错误：{e1}\n"
                f"方式2错误：{e2}\n"
                f"最终解决方案：\n"
                f"1. 手动删除 {WEIGHTS_ABS_PATH}\n"
                f"2. 执行：pip install --force-reinstall ultralytics==8.0.18\n"
                f"3. 重新运行脚本（自动下载完整权重）"
            )
    
    # 修复：解析device为合法对象
    parsed_device = parse_device(DEVICE)
    model = model.to(parsed_device)
    
    # 最终校验
    if model is None:
        raise RuntimeError("YOLO模型初始化返回None！")
    if not hasattr(model, "train"):
        raise AttributeError("YOLO模型无train方法！")
    print(f"✅ YOLO模型加载成功（使用设备：{parsed_device}）")
    return model

def check_config_file(config_path):
    """配置文件校验"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    for split in ['train', 'val', 'test']:
        split_path = os.path.normpath(config[split])
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"{split}集路径不存在：{split_path}")
    print(f"✅ 配置文件校验通过：{config_path}")
    return True

def train_baseline_model():
    """训练模型"""
    print("="*50)
    print("开始训练...")
    print("="*50)
    
    check_config_file(CONFIG_ABS_PATH)
    model = load_valid_yolo_model()
    os.makedirs(TRAIN_SAVE_ABS_PATH, exist_ok=True)
    
    # 解析device为字符串（适配train方法）
    parsed_device = parse_device(DEVICE)
    device_str = str(parsed_device).replace("cuda:", "") if parsed_device.type == "cuda" else "cpu"
    
    # 开始训练
    try:
        results = model.train(
            data=CONFIG_ABS_PATH,
            epochs=10,
            batch=2,
            imgsz=640,
            device=device_str,  # 传入字符串格式
            save=True,
            project=TRAIN_SAVE_ABS_PATH,
            name='baseline_yolov8n',
            verbose=False,
            seed=42,
            pretrained=True
        )
    except Exception as e:
        raise RuntimeError(f"训练过程报错：{e}")
    
    # 评估指标
    from utils.metrics_utils import calculate_metrics
    eval_results = model.val(verbose=False)
    metrics = calculate_metrics(eval_results)
    return metrics

if __name__ == "__main__":
    try:
        baseline_metrics = train_baseline_model()
        print("🎉 训练成功！")
        print(f"📌 mAP@0.5: {baseline_metrics['mAP@0.5']}% | 精度: {baseline_metrics['Precision']}%")
    except Exception as e:
        print(f"❌ 训练失败：{str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)