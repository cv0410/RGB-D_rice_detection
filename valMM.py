import warnings
warnings.filterwarnings('ignore')
import sys
import os
import numpy as np
from pathlib import Path
from prettytable import PrettyTable
from ultralytics.utils.torch_utils import model_info
from ultralytics import YOLO


# -------------------------- 并行验证环境配置 --------------------------
PROJECT_ROOT = Path("/root/autodl-tmp/RGB-D_rice_detection")
DATA_CONFIG_PATH = PROJECT_ROOT / "dataMM.yaml"
MODEL_PATH = PROJECT_ROOT / "ResTest/train/exp42/weights/best.pt"

# 路径验证
assert PROJECT_ROOT.exists(), f"项目根目录不存在：{PROJECT_ROOT}"
assert DATA_CONFIG_PATH.exists(), f"数据配置文件不存在：{DATA_CONFIG_PATH}"
assert MODEL_PATH.exists(), f"模型权重文件不存在：{MODEL_PATH}"

# 路径注入
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    print(f"✅ 已添加项目根目录到路径：{PROJECT_ROOT}")
os.environ["PYTHONPATH"] = f"{str(PROJECT_ROOT)}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"

# DDP端口配置
os.environ["MASTER_PORT"] = "52458"
print(f"✅ 已设置DDP验证端口：{os.environ['MASTER_PORT']}")

# 验证配置
VAL_CONFIG = {
    "device": "0,1,2,3,4,5,6,7",
    "split": "val",
    "use_simotm": "RGBT",
    "channels": 4,
    "project": "ResTest/val",
    "name": "exp",
    "batch": 16,
    "workers": 8,
}


# -------------------------- 辅助函数 --------------------------
def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


# -------------------------- 主验证逻辑（适配obb任务） --------------------------
if __name__ == '__main__':
    model = YOLO(str(MODEL_PATH))
    print(f"✅ 已加载模型：{MODEL_PATH}")
    print(f"🚀 启动多卡并行验证（设备：{VAL_CONFIG['device']}）")
    print(f"🔍 模型任务类型：{model.task}（已适配该类型的表格绘制）")

    # 执行验证
    result = model.val(
        data=str(DATA_CONFIG_PATH),
        split=VAL_CONFIG["split"],
        device=VAL_CONFIG["device"],
        use_simotm=VAL_CONFIG["use_simotm"],
        channels=VAL_CONFIG["channels"],
        project=VAL_CONFIG["project"],
        name=VAL_CONFIG["name"],
        batch=VAL_CONFIG["batch"],
        workers=VAL_CONFIG["workers"],
        verbose=False
    )
    
    # 生成表格（核心修改：加入obb任务类型）
    try:
        # 关键修改：将obb加入任务类型列表，适配定向边界框检测
        if model.task in ['detect', 'obb', 'rgbtdetect', 'rgbdetect']:
            if hasattr(result, 'box') and result.box is not None:
                length = result.box.p.size if hasattr(result.box, 'p') else 0
                model_names = list(result.names.values()) if hasattr(result, 'names') else []
                print(f"🔍 检测到类别数量：{length}，类别名称：{model_names}")

                if length > 0 and len(model_names) == length:
                    # 提取速度指标
                    preprocess_time_per_image = result.speed.get('preprocess', 0.0)
                    inference_time_per_image = result.speed.get('inference', 0.0)
                    postprocess_time_per_image = result.speed.get('postprocess', 0.0)
                    all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image
                    
                    # 提取模型信息
                    n_l, n_p, n_g, flops = model_info(model.model)
                    flops_g = flops / 1e9

                    # 打印提示
                    print('\n' + '-'*20 + '论文上的数据以以下结果为准' + '-'*20)
                    print('-'*20 + '论文上的数据以以下结果为准' + '-'*20)
                    print('-'*20 + '论文上的数据以以下结果为准' + '-'*20)

                    # 模型信息表格
                    model_info_table = PrettyTable()
                    model_info_table.title = "Model Info"
                    model_info_table.field_names = ["GFLOPs", "Parameters", "前处理时间/一张图", "推理时间/一张图", 
                                                   "后处理时间/一张图", "FPS(总流程)", "FPS(仅推理)", "Model File Size"]
                    model_info_table.add_row([
                        f'{flops_g:.1f}', 
                        f'{n_p:,}', 
                        f'{preprocess_time_per_image / 1000:.6f}s', 
                        f'{inference_time_per_image / 1000:.6f}s', 
                        f'{postprocess_time_per_image / 1000:.6f}s', 
                        f'{1000 / all_time_per_image:.2f}' if all_time_per_image != 0 else '0.00', 
                        f'{1000 / inference_time_per_image:.2f}' if inference_time_per_image != 0 else '0.00', 
                        f'{get_weight_size(MODEL_PATH)}MB'
                    ])
                    print(model_info_table)

                    # 模型指标表格
                    model_metrice_table = PrettyTable()
                    model_metrice_table.title = "Model Metrics"
                    model_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75", "mAP50-95"]
                    
                    for idx in range(length):
                        precision = result.box.p[idx] if hasattr(result.box, 'p') else 0.0
                        recall = result.box.r[idx] if hasattr(result.box, 'r') else 0.0
                        f1 = result.box.f1[idx] if hasattr(result.box, 'f1') else 0.0
                        ap50 = result.box.ap50[idx] if hasattr(result.box, 'ap50') else 0.0
                        # 处理all_ap维度
                        if hasattr(result.box, 'all_ap'):
                            if result.box.all_ap.ndim == 2 and result.box.all_ap.shape[1] >= 6:
                                ap75 = result.box.all_ap[idx, 5]  # 75% IoU
                            else:
                                ap75 = 0.0
                        else:
                            ap75 = 0.0
                        ap = result.box.ap[idx] if hasattr(result.box, 'ap') else 0.0

                        model_metrice_table.add_row([
                            model_names[idx], 
                            f"{precision:.4f}", 
                            f"{recall:.4f}", 
                            f"{f1:.4f}", 
                            f"{ap50:.4f}", 
                            f"{ap75:.4f}",
                            f"{ap:.4f}"
                        ])
                    
                    # 平均数据行
                    avg_precision = result.results_dict.get('metrics/precision(B)', 0.0)
                    avg_recall = result.results_dict.get('metrics/recall(B)', 0.0)
                    avg_f1 = np.mean(result.box.f1[:length]) if (hasattr(result.box, 'f1') and length > 0) else 0.0
                    avg_map50 = result.results_dict.get('metrics/mAP50(B)', 0.0)
                    avg_map75 = np.mean(result.box.all_ap[:length, 5]) if (hasattr(result.box, 'all_ap') and length > 0 and result.box.all_ap.ndim == 2) else 0.0
                    avg_map50_95 = result.results_dict.get('metrics/mAP50-95(B)', 0.0)

                    model_metrice_table.add_row([
                        "all(平均数据)", 
                        f"{avg_precision:.4f}", 
                        f"{avg_recall:.4f}", 
                        f"{avg_f1:.4f}", 
                        f"{avg_map50:.4f}", 
                        f"{avg_map75:.4f}", 
                        f"{avg_map50_95:.4f}"
                    ])
                    print(model_metrice_table)

                    # 保存结果
                    with open(result.save_dir / 'paper_data.txt', 'w+', errors="ignore", encoding="utf-8") as f:
                        f.write(str(model_info_table) + '\n\n')
                        f.write(str(model_metrice_table))
                    print('-'*20, f'结果已保存至{result.save_dir}/paper_data.txt', '-'*20)
                else:
                    print("❌ 类别数量为空或类别名称不匹配，无法绘制表格")
            else:
                print("❌ 未找到有效result.box属性，检查模型是否输出检测指标")
        else:
            print(f"❌ 模型任务类型为{model.task}，请在代码中添加该类型到判断列表")
    except Exception as e:
        print(f"❌ 绘制表格错误：{str(e)}")