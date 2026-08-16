import sys
import os
import warnings
from pathlib import Path

# ==================== 第一步：启动时设置环境变量（全局禁用CUDNN，最底层） ====================
# 强制禁用CUDNN v8 API（PyTorch官方环境变量，进程启动时生效，子进程自动继承）
os.environ["TORCH_CUDNN_V8_API_DISABLED"] = "1"
# 禁用CUDNN自动初始化（避免YOLO内部隐性启用）
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "0"
print(f"✅ 已设置全局环境变量：TORCH_CUDNN_V8_API_DISABLED=1（彻底禁用CUDNN）")

# -------------------------- 1. 路径配置（确保多模态模块可见） --------------------------
PROJECT_ROOT = Path("/root/autodl-tmp/RGB-D_rice_detection")  # 项目根目录
MODEL_CONFIG_PATH = PROJECT_ROOT / "ultralytics/cfg/models/Single-modal/Depth.yaml"  # 模型配置（保持你的OBB模型）
DATA_CONFIG_PATH = PROJECT_ROOT / "data_gray.yaml"  # 数据配置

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
    "cache": True,
    "exist_ok": False,
    "amp": True,  # 保留你的混合精度配置（如需兼容可改为False）
    "use_simotm": "Gray16bit",  # 你的RGB模态配置
    "channels": 1,  # RGB对应3通道
    # "use_simotm": "Gray16bit",  # 你的RGB模态配置
    # "channels": 1,  # RGB对应3通道
    "project": "runs/train",
    "name": "exp",
    "cos_lr": True,
    # 如需指定模态，取消注释（根据你的YOLOMM支持的参数调整）
    # "modality": "rgb",  # 或"rgbd"等，取决于你的多模态代码
}


# -------------------------- 3. 训练执行（使用YOLOMM） --------------------------
def run_yolommm_ddp_train():
    # ==================== 第二步：代码层面双重禁用（防止环境变量失效） ====================
    import torch
    import numpy as np
    import random

    # 1. 底层CUDNN禁用（覆盖所有可能的启用路径）
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = False  # 禁用TF32精度相关的CUDNN调用
    torch.backends.cudnn.allow_fp16 = False  # 禁用FP16精度相关的CUDNN调用

    # 2. 验证CUDNN状态（打印确认，方便排查）
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    cudnn_enabled = torch.backends.cudnn.enabled
    if local_rank == 0 or local_rank == -1:  # 单卡或主卡打印，避免重复输出
        print(f"✅ 子进程（LOCAL_RANK={local_rank}）CUDNN启用状态：{cudnn_enabled}（应为False）")

    # 3. 固定所有随机源（多卡一致性保障，避免精度波动）
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多卡训练必须保留
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    # ==================================================================================

    # 必须在CUDNN禁用后，再导入YOLO（关键！避免导入时初始化CUDNN）
    from ultralytics import YOLO  # 这里的YOLOMM是你的多模态类

    print(f"\n📊 训练参数：{TRAIN_CONFIG}")
    print(f"📌 模型配置：{MODEL_CONFIG_PATH}")
    print(f"📌 数据配置：{DATA_CONFIG_PATH}")

    # 初始化YOLOMM模型
    model = YOLO(str(MODEL_CONFIG_PATH))
    print(f"✅ 子进程（LOCAL_RANK={local_rank}）已初始化YOLO OBB模型")

    try:
        print(f"\n🚀 启动训练（设备：{TRAIN_CONFIG['device']}，LOCAL_RANK={local_rank}）")
        # 调用YOLOMM的train方法，传递配置参数（保持你的原有参数不变）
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
        # 增加结果判空，避免AttributeError（之前的核心修复）
        if results is not None:
            print(f"\n🎉 训练完成！结果保存于：{results.save_dir}（LOCAL_RANK={local_rank}）")
        else:
            print(f"\n🎉 训练完成！未返回结果对象（LOCAL_RANK={local_rank}，正常现象）")
        return results
    except Exception as e:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        print(f"\n❌ 训练失败（LOCAL_RANK={local_rank}）：{str(e)}")
        # 常见错误处理
        if "out of memory" in str(e).lower():
            print(f"💡 建议：减小batch_size（当前为{TRAIN_CONFIG['batch']}）")
        if "address already in use" in str(e).lower():
            print(f"💡 建议：修改MASTER_PORT（当前{os.environ['MASTER_PORT']}）")
        if "not a valid argument" in str(e).lower():
            print("💡 检查参数是否被YOLO支持，移除无效参数")
        # 兼容提示：若amp=True报错，可改为False
        if "amp" in str(e).lower() and TRAIN_CONFIG["amp"]:
            print("💡 提示：禁用CUDNN后混合精度可能不兼容，建议将amp改为False")
        raise


# -------------------------- 4. 启动入口 --------------------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)  # 过滤timm库等未来警告
    run_yolommm_ddp_train()