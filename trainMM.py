
import sys
import os
import warnings
import random
import numpy as np
import torch
from pathlib import Path

# -------------------------- 核心新增：全链路seed固定 + CUDNN禁用 --------------------------
# 1. 全链路seed固定（确保训练可复现）
os.environ["PYTHONHASHSEED"] = "0"  # Python hash seed
random.seed(0)                     # random seed
np.random.seed(0)                  # numpy seed
torch.manual_seed(0)               # PyTorch CPU seed
if torch.cuda.is_available():
    torch.cuda.manual_seed(0)      # PyTorch GPU single card seed
    torch.cuda.manual_seed_all(0)  # PyTorch GPU multi-card seed
    torch.cuda.set_sync_debug_mode(1)  # 禁用GPU异步执行，提升可复现性

# 2. CUDNN禁用（避免非确定性算法影响可复现性）
os.environ["TORCH_CUDNN_V8_API_DISABLED"] = "1"
if torch.cuda.is_available():
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.allow_fp16 = False
# 禁用PyTorch TF32精度（避免数值精度差异）
torch.backends.cuda.matmul.allow_tf32 = False

print(f"✅ 已启用全链路seed固定（seed=0）+ CUDNN禁用")

# -------------------------- 1. 路径配置（确保多模态模块可见） --------------------------
PROJECT_ROOT = Path("/root/autodl-tmp/RGB-D_rice_detection")  # 项目根目录
MODEL_CONFIG_PATH = PROJECT_ROOT / "ultralytics/cfg/models/Multimodal/RDFFR-Net.yaml"  # 模型配置
# MODEL_CONFIG_PATH = PROJECT_ROOT / "ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion-TransformerFusionBlock.yaml"  # 模型配置
DATA_CONFIG_PATH = PROJECT_ROOT / "dataMM.yaml"  # 数据配置

# 验证路径有效性
assert PROJECT_ROOT.exists(), f"项目根目录不存在：{PROJECT_ROOT}"
assert MODEL_CONFIG_PATH.exists(), f"模型配置文件不存在：{MODEL_CONFIG_PATH}"
assert DATA_CONFIG_PATH.exists(), f"数据配置文件不存在：{DATA_CONFIG_PATH}"

# 注入路径到Python搜索路径（解决DDP子进程模块找不到问题）
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    print(f"✅ 已添加项目根目录到路径：{PROJECT_ROOT}")
os.environ["PYTHONPATH"] = f"{str(PROJECT_ROOT)}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"

# 固定DDP端口（避免冲突）
os.environ["MASTER_PORT"] = "52457"  # 端口冲突时改为52458等
print(f"✅ 已设置DDP通信端口：{os.environ['MASTER_PORT']}")

# -------------------------- 2. 训练参数配置（适配YOLOMM） --------------------------
TRAIN_CONFIG = {
    "epochs": 300,
    "batch": 32,  # 总batch_size（多卡时自动分配，如8卡则每卡1）
    "device": "0,1,2,3,4,5,6,7",  # 单卡测试用"0"，多卡训练改为"0,1,2,3,4,5,6,7"
    "cache": False,
    "exist_ok": False,
    "amp": True,  # 混合精度训练
    "use_simotm": "RGBT",
    "channels": 4,
    "project": "ResTest/train",
    "name": "exp",
    "cos_lr": True,
    # 如需指定模态，取消注释（根据你的YOLOMM支持的参数调整）
    # "modality": "rgb",  # 或"rgbd"等，取决于你的多模态代码
}

# -------------------------- 3. 训练执行（使用YOLOMM） --------------------------
def run_yolommm_ddp_train():
    # 必须从你的项目中导入YOLOMM（确保PROJECT_ROOT已加入路径）
    from ultralytics import YOLO  # 这里的YOLOMM是你的多模态类

    print(f"\n📊 训练参数：{TRAIN_CONFIG}")
    print(f"📌 模型配置：{MODEL_CONFIG_PATH}")
    print(f"📌 数据配置：{DATA_CONFIG_PATH}")

    # 初始化YOLOMM模型
    model = YOLO(str(MODEL_CONFIG_PATH))
    print("✅ 已初始化YOLO多模态模型")

    try:
        print(f"\n🚀 启动训练（设备：{TRAIN_CONFIG['device']}）")
        # 调用YOLOMM的train方法，传递配置参数
        results = model.train(
            data=str(DATA_CONFIG_PATH),
            epochs=TRAIN_CONFIG["epochs"],
            batch=TRAIN_CONFIG["batch"],
            device=TRAIN_CONFIG["device"],
            cache=TRAIN_CONFIG["cache"],
            exist_ok=TRAIN_CONFIG["exist_ok"],
            amp=TRAIN_CONFIG["amp"],
            use_simotm=TRAIN_CONFIG["use_simotm"],
            channels=TRAIN_CONFIG["channels"],
            project=TRAIN_CONFIG["project"],
            name=TRAIN_CONFIG["name"],
            cos_lr=TRAIN_CONFIG["cos_lr"],
            # 如需其他参数（如modality），在此添加
        )
        print(f"\n🎉 训练完成！结果保存于：{results.save_dir}")
        return results
    except Exception as e:
        print(f"\n❌ 训练失败：{str(e)}")
        # 常见错误处理
        if "out of memory" in str(e).lower():
            print(f"💡 建议：减小batch_size（当前为{TRAIN_CONFIG['batch']}）")
        if "address already in use" in str(e).lower():
            print(f"💡 建议：修改MASTER_PORT（当前{os.environ['MASTER_PORT']}）")
        if "not a valid argument" in str(e).lower():
            print("💡 检查参数是否被YOLO支持，移除无效参数")
        raise

# -------------------------- 4. 启动入口 --------------------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)  # 过滤无关警告
    run_yolommm_ddp_train()