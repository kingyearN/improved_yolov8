import os
import sys
import cv2
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

# ========== 配置项 ==========

# PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = r"D:\PyProjecrs\improved_yolov8"
sys.path.append(PROJECT_ROOT)  # 添加项目根路径

# 禁用Sentry
os.environ["SENTRY_OPT_OUT"] = "1"
DEVICE = "auto"  # 支持auto自动解析

# ========== 全绝对路径定义（无需修改） ==========
WEIGHTS_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "yolov8n.pt"))
# 测试图片全绝对路径（可自行替换）
IMG_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "data/VOCdevkit/YOLOFormat/images/test/000001.jpg"))
# 推理结果保存全绝对路径
PRED_SAVE_ABS_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, "predict_results"))

def cv2_imread_win(abs_path):
    """Win下读取中文路径图片（全绝对路径）"""
    stream = open(abs_path, 'rb')
    bytes_data = bytearray(stream.read())
    np_data = np.asarray(bytes_data, dtype=np.uint8)
    return cv2.imdecode(np_data, cv2.IMREAD_COLOR)

def predict_single_image():
    """单图推理（全绝对路径，Win11适配）"""
    # 创建保存目录（全绝对路径）
    os.makedirs(PRED_SAVE_ABS_PATH, exist_ok=True)
    
    # 校验文件（全绝对路径）
    if not os.path.exists(WEIGHTS_ABS_PATH):
        print(f"❌ 权重文件不存在：{WEIGHTS_ABS_PATH}")
        sys.exit(1)
    if not os.path.exists(IMG_ABS_PATH):
        print(f"❌ 测试图片不存在：{IMG_ABS_PATH}")
        print(f"💡 替换为实际存在的图片绝对路径：{IMG_ABS_PATH}")
        sys.exit(1)
    
    # 加载改进模型（使用auto解析）
    print(f"📌 加载改进YOLOv8模型：{WEIGHTS_ABS_PATH}")
    from models.improved_yolov8 import build_improved_yolov8
    model = build_improved_yolov8(device=DEVICE)
    
    # 读取图片（全绝对路径，Win中文路径兼容）
    img = cv2_imread_win(IMG_ABS_PATH)
    
    # 推理
    results = model(img)
    
    # 可视化检测结果
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # 解析检测框
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names[cls_id]
            
            # 绘制框和标签
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{cls_name} {conf:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 保存结果（全绝对路径，Win中文路径兼容）
    img_name = os.path.basename(IMG_ABS_PATH)
    save_img_abs_path = os.path.normpath(os.path.join(PRED_SAVE_ABS_PATH, img_name))
    cv2.imencode('.jpg', img)[1].tofile(save_img_abs_path)
    print(f"✅ 推理结果已保存：{save_img_abs_path}")
    
    # 显示结果
    cv2.imshow("Improved YOLOv8 Detection (Win11)", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    predict_single_image()