import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ==================== 配置区域 ====================
MODEL_PATH = ""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 输入RGB图像路径
RGB_IMAGE = ""
# 输入深度图路径（需与RGB图像对齐）
DEPTH_IMAGE = ""
# 输出结果图片路径（需包含文件名）
OUTPUT_IMAGE = ""

# 深度图参数（与之前一致）
DEPTH_UNIT = 0.001                     # 深度像素值到米的转换因子（1mm = 0.001m）
DEPTH_MAX = 10.0                       # 深度图有效最大值（米），用于归一化
CONF_THRESHOLD = 0.5                    # 置信度阈值
NMS_THRESHOLD = 0.5                     # NMS 阈值
# =================================================

# -------------------- 模型加载 --------------------
def load_model(model_path: str) -> YOLO:
    """加载多模态模型"""
    model = YOLO(model_path)
    if DEVICE.type == 'cuda':
        model.model.to(DEVICE)
    print("模型加载成功")
    return model

# -------------------- 深度图处理 --------------------
def read_depth_image(depth_path: str) -> np.ndarray:
    """读取深度图，返回float32数组（单位：米）"""
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"深度图文件不存在: {depth_path}")
    depth = depth.astype(np.float32) * DEPTH_UNIT
    return depth

# -------------------- 推理 + 可视化 --------------------
def detect_and_visualize(model: YOLO, rgb_path: str, depth_path: str, out_path: str):
    """读取RGB和深度图，构建4通道输入，推理并保存可视化结果（增强版）"""
    # 读取RGB
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if rgb is None:
        print(f"错误：无法读取RGB图像 {rgb_path}")
        return

    # 读取深度图
    depth = read_depth_image(depth_path)
    if depth.shape[:2] != rgb.shape[:2]:
        print(f"错误：深度图尺寸 {depth.shape} 与RGB {rgb.shape} 不匹配")
        return

    # 将深度图归一化到0-255（与RGB范围一致）
    depth_norm = np.clip(depth / DEPTH_MAX, 0, 1)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    depth_channel = depth_uint8[..., np.newaxis]  # (H, W, 1)

    # 拼接为4通道图像 (H, W, 4)
    multimodal_img = np.concatenate([rgb, depth_channel], axis=2)
    print(f"多模态图像形状: {multimodal_img.shape}")

    # 模型推理
    results = model.predict(
        multimodal_img,
        imgsz=640,
        conf=CONF_THRESHOLD,
        iou=NMS_THRESHOLD,
        verbose=False,
        use_simotm="RGBT",
        channels=4
    )

    if len(results) == 0:
        print("未检测到任何目标")
        return

    result = results[0]
    img_vis = rgb.copy()  # 在RGB图像上绘制检测框

    if result.obb is not None:
        obb = result.obb
        xywhr = obb.xywhr.cpu().numpy()  # (N,5)
        confs = obb.conf.cpu().numpy()

        # 增强绘制的参数
        box_color = (255, 0, 0)          # 亮蓝色
        box_thickness = 4                 # 框线宽
        center_color = (0, 0, 255)        # 红色中心点
        text_color = (255, 255, 255)       # 文字颜色（白色）
        text_bg_color = (0, 0, 0)          # 文字背景色（黑色）
        font_scale = 0.8                   # 字体大小
        font_thickness = 2                  # 文字线宽
        font = cv2.FONT_HERSHEY_SIMPLEX

        for i in range(len(xywhr)):
            x, y, w, h, angle_rad = xywhr[i]
            conf = confs[i]
            angle_deg = np.degrees(angle_rad)

            # 绘制旋转框（使用抗锯齿线条）
            rect = ((float(x), float(y)), (float(w), float(h)), angle_deg)
            box_pts = cv2.boxPoints(rect)
            box_pts = np.int32(box_pts)
            cv2.drawContours(img_vis, [box_pts], 0, box_color, box_thickness, cv2.LINE_AA)

            # 中心点标记
            cv2.circle(img_vis, (int(x), int(y)), 5, center_color, -1, cv2.LINE_AA)

            # 生成标签文本
            label = f"rice:{conf:.2f}"

            # 计算文字尺寸，用于绘制背景框
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
            text_x = int(x) - 20
            text_y = int(y) - 10
            # 背景矩形左上角和右下角
            bg_pt1 = (text_x - 2, text_y - text_h - 2)
            bg_pt2 = (text_x + text_w + 2, text_y + baseline + 2)

            # 绘制半透明背景（可选，这里用不透明矩形）
            cv2.rectangle(img_vis, bg_pt1, bg_pt2, text_bg_color, -1)  # -1 表示填充

            # 在背景上绘制文字
            cv2.putText(img_vis, label, (text_x, text_y),
                        font, font_scale, text_color, font_thickness, cv2.LINE_AA)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img_vis)
    print(f"检测结果已保存到 {out_path}")

def main():
    model = load_model(MODEL_PATH)
    detect_and_visualize(model, RGB_IMAGE, DEPTH_IMAGE, OUTPUT_IMAGE)

if __name__ == "__main__":
    main()