import os
import sys
import xml.etree.ElementTree as ET
import shutil
from tqdm import tqdm
import yaml

# ========== 配置项 ==========
PROJECT_ROOT = r"D:\PyProjecrs\improved_yolov8"
## PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 自动获取项目根
VOCDEVKIT_DIR = os.path.join(PROJECT_ROOT, "data/VOCdevkit")  # VOC数据集根目录
YOLO_SAVE_DIR = os.path.join(VOCDEVKIT_DIR, "YOLOFormat")     # YOLO格式保存目录

# VOC20类别映射
VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

def convert_annotation(xml_abs_path, txt_abs_path):
    """XML标注转YOLO格式（跨平台编码兼容）"""
    try:
        # 解决XML编码问题
        parser = ET.XMLParser(encoding='utf-8')
        tree = ET.parse(xml_abs_path, parser=parser)
        root = tree.getroot()
        size = root.find('size')
        
        if size is None:
            print(f"⚠️ {xml_abs_path} 缺少size标签，跳过")
            return
        
        w = int(size.find('width').text)
        h = int(size.find('height').text)
        
        if w == 0 or h == 0:
            print(f"⚠️ {xml_abs_path} 宽高为0，跳过")
            return
        
        with open(txt_abs_path, 'w', encoding='utf-8') as f:
            for obj in root.iter('object'):
                difficult = obj.find('difficult').text if obj.find('difficult') is not None else '0'
                cls = obj.find('name').text
                if cls not in VOC_CLASSES or int(difficult) == 1:
                    continue
                
                cls_id = VOC_CLASSES.index(cls)
                xmlbox = obj.find('bndbox')
                xmin = float(xmlbox.find('xmin').text)
                xmax = float(xmlbox.find('xmax').text)
                ymin = float(xmlbox.find('ymin').text)
                ymax = float(xmlbox.find('ymax').text)
                
                # 归一化坐标（防止越界）
                x = max(0, min(1, (xmin + xmax) / 2 / w))
                y = max(0, min(1, (ymin + ymax) / 2 / h))
                bw = max(0, min(1, (xmax - xmin) / w))
                bh = max(0, min(1, (ymax - ymin) / h))
                
                f.write(f"{cls_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
    except Exception as e:
        print(f"⚠️ 转换标注失败 {xml_abs_path}：{str(e)[:50]}")

def voc2yolo():
    """批量转换VOC数据集为YOLO格式（跨平台适配）"""
    # 创建YOLO格式目录
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(YOLO_SAVE_DIR, 'images', split)
        lbl_dir = os.path.join(YOLO_SAVE_DIR, 'labels', split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
    
    # 处理训练/验证/测试集
    split_config = {
        'train': [
            os.path.join(VOCDEVKIT_DIR, 'VOC2007/ImageSets/Main/train.txt'),
            os.path.join(VOCDEVKIT_DIR, 'VOC2012/ImageSets/Main/train.txt')
        ],
        'val': [
            os.path.join(VOCDEVKIT_DIR, 'VOC2007/ImageSets/Main/val.txt'),
            os.path.join(VOCDEVKIT_DIR, 'VOC2012/ImageSets/Main/val.txt')
        ],
        'test': [
            os.path.join(VOCDEVKIT_DIR, 'VOC2007/ImageSets/Main/test.txt')
        ]
    }
    
    for split, txt_files in split_config.items():
        total = 0
        for txt_file in txt_files:
            if not os.path.exists(txt_file):
                print(f"⚠️ 数据集列表文件不存在：{txt_file}")
                continue
            
            with open(txt_file, 'r', encoding='utf-8') as f:
                img_ids = [line.strip() for line in f if line.strip()]
            
            # 批量转换
            for img_id in tqdm(img_ids, desc=f"转换{split}集"):
                # 查找XML和图片文件
                xml_paths = [
                    os.path.join(VOCDEVKIT_DIR, f"VOC2007/Annotations/{img_id}.xml"),
                    os.path.join(VOCDEVKIT_DIR, f"VOC2012/Annotations/{img_id}.xml")
                ]
                img_paths = [
                    os.path.join(VOCDEVKIT_DIR, f"VOC2007/JPEGImages/{img_id}.jpg"),
                    os.path.join(VOCDEVKIT_DIR, f"VOC2012/JPEGImages/{img_id}.jpg")
                ]
                
                # 找到存在的文件
                xml_path = next((p for p in xml_paths if os.path.exists(p)), None)
                img_path = next((p for p in img_paths if os.path.exists(p)), None)
                
                if xml_path is None or img_path is None:
                    continue
                
                # 转换标注
                txt_path = os.path.join(YOLO_SAVE_DIR, 'labels', split, f"{img_id}.txt")
                convert_annotation(xml_path, txt_path)
                
                # 复制图片
                try:
                    dst_img_path = os.path.join(YOLO_SAVE_DIR, 'images', split, f"{img_id}.jpg")
                    shutil.copy2(img_path, dst_img_path)  # 保留元数据
                    total += 1
                except Exception as e:
                    print(f"⚠️ 复制图片失败 {img_path}：{str(e)[:30]}")
        
        print(f"✅ {split}集转换完成：{total} 张图片")

if __name__ == "__main__":
    # 添加项目根路径
    sys.path.append(PROJECT_ROOT)
    
    # 检查VOC数据集目录
    if not os.path.exists(VOCDEVKIT_DIR):
        print(f"❌ VOC数据集目录不存在：{VOCDEVKIT_DIR}")
        print("💡 请将VOC2007/VOC2012放入该目录")
        sys.exit(1)
    
    # 转换数据集
    voc2yolo()
    print(f"\n✅ 数据集转换完成！生成目录：{YOLO_SAVE_DIR}")