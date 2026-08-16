import os
import cv2
import numpy as np
import torch
import pandas as pd
from typing import List, Optional
from ultralytics import YOLO

# ==================== 配置区域 ====================
MODEL_PATH = ""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RGB_IMAGE_DIR = ""
DEPTH_IMAGE_DIR = ""
OUTPUT_CSV = ""
VIS_DIR = ""

DEPTH_UNIT = 0.001                     # 深度像素值到米的转换因子（1mm = 0.001m）
DEPTH_MAX = 10.0                       # 深度图有效最大值（米），用于归一化
USE_NEIGHBORHOOD = True                 # 中心点深度无效时使用邻域中位数
NEIGHBORHOOD_SIZE = 5                   # 邻域窗口大小

CONF_THRESHOLD = 0.5                    # 置信度阈值
NMS_THRESHOLD = 0.5                     # NMS 阈值

SAVE_VISUALIZATION = True                # 是否保存可视化结果图

# 相机内参（官方焦距，针对原始分辨率 1920×1080）
FX_ORIG = 3062.76                        # 水平方向焦距（像素）
FY_ORIG = 3062.76                        # 垂直方向焦距（像素）
MODEL_INPUT_SIZE = 640                    # 模型输入图像尺寸（imgsz）

# 深度无效时的默认值（当整图无有效深度时使用）
DEFAULT_DEPTH = 1.0                       # 单位：米
# =================================================

# -------------------- 模型加载 --------------------
def load_model(model_path: str) -> YOLO:
    """加载模型，不进行手动预热（让Ultralytics内部处理）"""
    model = YOLO(model_path)
    if DEVICE.type == 'cuda':
        model.model.to(DEVICE)
    print("模型加载成功")
    return model

def detect_objects(model: YOLO, image: np.ndarray) -> List[dict]:
    """
    对4通道图像进行推理，返回检测框列表。
    image: (H, W, 4) 数组，前3通道为BGR，第4通道为深度（0-255 uint8）
    """
    if image is None or len(image.shape) != 3 or image.shape[2] != 4:
        print(f"[ERROR] 输入图像必须是4通道，当前形状: {image.shape}")
        return []

    results = model.predict(
        image,
        imgsz=MODEL_INPUT_SIZE,
        conf=CONF_THRESHOLD,
        iou=NMS_THRESHOLD,
        verbose=False,
        use_simotm="RGBT",
        channels=4
    )

    detections = []
    if len(results) == 0:
        return detections
    result = results[0]

    if result.obb is not None:
        obb = result.obb
        xywhr = obb.xywhr.cpu().numpy()  # 形状 (N, 5)
        conf = obb.conf.cpu().numpy()
        cls = obb.cls.cpu().numpy().astype(int)

        h, w = image.shape[:2]  # 原图尺寸 (1080, 1920)
        for i in range(len(xywhr)):
            x, y, w_box, h_box, angle_rad = xywhr[i]
            # 直接使用坐标（假设已经是绝对像素坐标）
            x_abs = float(x)
            y_abs = float(y)
            w_abs = float(w_box)
            h_abs = float(h_box)
            angle_deg = np.degrees(angle_rad)

            # 简单检查坐标是否在图像范围内（允许少量越界，但太大则跳过）
            if x_abs < -50 or x_abs > w + 50 or y_abs < -50 or y_abs > h + 50:
                print(f"[WARN] 检测框中心 ({x_abs:.1f}, {y_abs:.1f}) 超出图像范围过多，跳过")
                continue

            detections.append({
                'bbox': [x_abs, y_abs, w_abs, h_abs, angle_deg],
                'score': float(conf[i]),
                'label': int(cls[i])
            })

        print(f"[DEBUG] 有效检测框数量: {len(detections)}")
    return detections
# -------------------------------------------------

# -------------------- 可视化函数 --------------------
def draw_rotated_box(image: np.ndarray, box: dict, color=(0,255,0), thickness=2):
    """
    在图像上绘制旋转框，并显示局部ID、类别和置信度
    box: 包含 'bbox', 'score', 'label', 以及可选的 'local_id'
    """
    x, y, w, h, angle = box['bbox']
    rect = ((x, y), (w, h), angle)
    box_pts = cv2.boxPoints(rect)
    box_pts = np.int32(box_pts)
    cv2.drawContours(image, [box_pts], 0, color, thickness)
    cv2.circle(image, (int(x), int(y)), 3, (0,0,255), -1)
    # 显示局部ID（如果有）、类别和置信度
    local_id = box.get('local_id', '?')
    label = f"ID{local_id}:{box['label']}:{box['score']:.2f}"
    cv2.putText(image, label, (int(x)-20, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
# -------------------------------------------------

# -------------------- 深度图处理 --------------------
def read_depth_image(depth_path: str) -> np.ndarray:
    """读取深度图，返回float32数组（单位：米）"""
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"深度图文件不存在: {depth_path}")
    depth = depth.astype(np.float32) * DEPTH_UNIT
    return depth

def get_depth_at_point(depth: np.ndarray, x: int, y: int) -> Optional[float]:
    """获取指定像素点的深度值（米），无效返回None"""
    h, w = depth.shape
    if x < 0 or x >= w or y < 0 or y >= h:
        return None
    z = depth[y, x]
    if z <= 0 or np.isnan(z) or np.isinf(z):
        return None
    return z

def get_depth_with_neighborhood(depth: np.ndarray, x: int, y: int, kernel_size: int = 5) -> Optional[float]:
    """获取中心点周围邻域的有效深度中位数"""
    h, w = depth.shape
    half = kernel_size // 2
    x1 = max(0, x - half)
    x2 = min(w, x + half + 1)
    y1 = max(0, y - half)
    y2 = min(h, y + half + 1)
    patch = depth[y1:y2, x1:x2]
    valid = patch[(patch > 0) & (~np.isnan(patch)) & (~np.isinf(patch))]
    if len(valid) == 0:
        return None
    return float(np.median(valid))

def get_global_depth_median(depth: np.ndarray) -> Optional[float]:
    """获取整张深度图的有效深度中位数，若无有效点则返回None"""
    valid = depth[(depth > 0) & (~np.isnan(depth)) & (~np.isinf(depth))]
    if len(valid) == 0:
        return None
    return float(np.median(valid))
# -------------------------------------------------

# -------------------- 主处理流程 --------------------
def process_image_pair(model: YOLO, rgb_path: str, depth_path: str) -> List[dict]:
    """处理一对RGB和深度图像，返回检测结果列表（包含局部编号和实际尺寸），并可选保存可视化图像"""
    # 读取RGB
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if rgb is None:
        print(f"警告：无法读取RGB图像 {rgb_path}，跳过")
        return []

    # 读取深度图
    depth = read_depth_image(depth_path)
    if depth.shape[:2] != rgb.shape[:2]:
        print(f"警告：深度图尺寸 {depth.shape} 与RGB {rgb.shape} 不匹配，跳过")
        return []

    # 获取原始图像尺寸
    orig_h, orig_w = rgb.shape[:2]

    # 计算缩放后的焦距
    fx_used = FX_ORIG * (MODEL_INPUT_SIZE / orig_w)
    fy_used = FY_ORIG * (MODEL_INPUT_SIZE / orig_h)

    # 将深度图归一化到0-255（与RGB范围一致）
    depth_norm = np.clip(depth / DEPTH_MAX, 0, 1)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    depth_channel = depth_uint8[..., np.newaxis]

    # 拼接为4通道图像
    multimodal_img = np.concatenate([rgb, depth_channel], axis=2)
    print(f"[DEBUG] 多模态图像形状: {multimodal_img.shape}, dtype: {multimodal_img.dtype}")

    # 目标检测
    detections = detect_objects(model, multimodal_img)

    # 预先计算整图有效深度中位数，用于填充无效深度
    global_median_depth = get_global_depth_median(depth)
    if global_median_depth is None:
        print("[WARN] 整张深度图无有效深度，将使用默认值 {DEFAULT_DEPTH} 米填充")
        global_median_depth = DEFAULT_DEPTH

    # 为每个检测框获取实际深度值，计算实际尺寸，并分配局部编号
    results = []
    for idx, det in enumerate(detections):
        x, y, w_px, h_px, angle = det['bbox']
        x_int, y_int = int(round(x)), int(round(y))

        # 尝试获取深度（先取中心点，再尝试邻域）
        depth_val = get_depth_at_point(depth, x_int, y_int)
        depth_valid = True
        if depth_val is None and USE_NEIGHBORHOOD:
            depth_val = get_depth_with_neighborhood(depth, x_int, y_int, NEIGHBORHOOD_SIZE)
            if depth_val is None:
                depth_valid = False
                depth_val = global_median_depth
                print(f"警告：检测框中心 ({x_int}, {y_int}) 深度无效，使用全局中位数 {depth_val:.3f} 米替代")
        elif depth_val is None:
            depth_valid = False
            depth_val = global_median_depth
            print(f"警告：检测框中心 ({x_int}, {y_int}) 深度无效，使用全局中位数 {depth_val:.3f} 米替代")

        # 计算实际尺寸
        actual_width = (w_px * depth_val) / fx_used
        actual_height = (h_px * depth_val) / fy_used

        results.append({
            'image': os.path.basename(rgb_path),
            'local_id': idx,
            'x': x,
            'y': y,
            'depth': depth_val,
            'depth_valid': depth_valid,      # True 表示从原始深度图有效获取，False 表示使用填充值
            'width_px': w_px,
            'height_px': h_px,
            'angle': angle,
            'actual_width': actual_width,
            'actual_height': actual_height,
            'score': det['score'],
            'label': det['label']
        })

    # 如果需要保存可视化，则在RGB图像上绘制检测框
    if SAVE_VISUALIZATION and results:
        vis_img = rgb.copy()
        for res in results:
            box = {
                'bbox': [res['x'], res['y'], res['width_px'], res['height_px'], res['angle']],
                'score': res['score'],
                'label': res['label'],
                'local_id': res['local_id']
            }
            draw_rotated_box(vis_img, box)
        os.makedirs(VIS_DIR, exist_ok=True)
        base_name = os.path.basename(rgb_path)
        vis_path = os.path.join(VIS_DIR, base_name)
        cv2.imwrite(vis_path, vis_img)
        print(f"可视化结果已保存到 {vis_path}")

    return results

def main():
    print(f"加载模型从 {MODEL_PATH} ...")
    model = load_model(MODEL_PATH)

    rgb_files = sorted([f for f in os.listdir(RGB_IMAGE_DIR) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

    all_results = []
    global_id = 0

    for rgb_file in rgb_files:
        base_name = os.path.splitext(rgb_file)[0]
        depth_candidates = [base_name + ext for ext in ['.png', '.tiff', '.exr']]
        depth_path = None
        for cand in depth_candidates:
            cand_path = os.path.join(DEPTH_IMAGE_DIR, cand)
            if os.path.exists(cand_path):
                depth_path = cand_path
                break
        if depth_path is None:
            print(f"找不到 {rgb_file} 对应的深度图，跳过")
            continue

        rgb_path = os.path.join(RGB_IMAGE_DIR, rgb_file)
        print(f"处理: {rgb_file}")
        results = process_image_pair(model, rgb_path, depth_path)

        for res in results:
            global_id += 1
            res['global_id'] = global_id

        all_results.extend(results)

    if all_results:
        df = pd.DataFrame(all_results)
        # 调整列顺序
        cols = ['global_id', 'image', 'local_id', 'x', 'y', 'depth', 'depth_valid',
                'width_px', 'height_px', 'actual_width', 'actual_height',
                'angle', 'score', 'label']
        df = df[cols]
        os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"结果已保存到 {OUTPUT_CSV}")
        print(f"共处理 {len(all_results)} 个目标，全局ID从1到{global_id}")
    else:
        print("没有检测到任何目标。")

if __name__ == "__main__":
    main()